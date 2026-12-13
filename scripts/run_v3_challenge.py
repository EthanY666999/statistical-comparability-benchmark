"""Execute a sealed V3 challenge matrix with bounded, traceable transport recovery."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comparison_bench.budget import DEFAULT_LEDGER, summary as ledger_summary
from report_neutral_v3 import MODES


def attempted_without_transport_error(directory):
    return sum(
        "execution_error" not in json.loads(file.read_text(encoding="utf-8"))
        for file in directory.glob("call-*.json")
    )


def execute_conditions(directory, cap, parallel_conditions, plans):
    need = sum(expected - attempted_without_transport_error(directory / name)
               for name, (expected, _) in plans.items())
    if ledger_summary(DEFAULT_LEDGER)["subscription_calls_reserved"] + need > cap:
        raise ValueError(f"Not enough local subscription allowance for {need} missing initial batches.")

    def run_one(entry):
        name, (expected_batches, args) = entry
        path = directory / name
        if attempted_without_transport_error(path) == expected_batches and (path / "summary.json").is_file():
            return name, 0
        common = [sys.executable, "-m", "comparison_bench", "run", *args, "--output", str(path),
                  "--pro-cap", str(cap), "--max-calls", str(expected_batches)]
        with (directory / f"{name}.log").open("a", encoding="utf-8") as log:
            for attempt in (1, 2):
                resume = ["--resume"] if (path / "config.json").exists() else []
                log.write(f"\nLaunch attempt {attempt}, resume={bool(resume)}\n")
                log.flush()
                result = subprocess.run([*common, *resume], stdout=log, stderr=subprocess.STDOUT)
                completed = attempted_without_transport_error(path)
                if result.returncode == 0 and completed == expected_batches:
                    return name, 0
                if result.returncode not in (0, 1) or not (path / "config.json").exists():
                    return name, result.returncode or 1
                available = cap - ledger_summary(DEFAULT_LEDGER)["subscription_calls_reserved"]
                if completed + available < expected_batches:
                    return name, result.returncode or 1
        return name, 1

    with ThreadPoolExecutor(max_workers=parallel_conditions) as pool:
        return dict(pool.map(run_one, plans.items()))


def run(directory, cap, selected, parallel_conditions):
    manifest = json.loads((directory / "freeze.json").read_text(encoding="utf-8"))
    sealed_inputs = {**manifest["files"], **manifest["runner_sha256"],
                     **manifest.get("prespecified_analysis_sha256", {})}
    for path, digest in sealed_inputs.items():
        if sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Sealed file changed: {path}.")
    conditions = manifest["conditions"]
    chosen = selected or list(conditions)
    if len(chosen) != len(set(chosen)) or set(chosen).difference(conditions):
        raise ValueError("Conditions must be unique and listed in the freeze.")
    plans = {}
    for name in chosen:
        mode = name.split("-", 1)[1]
        view, verdict_only, _ = MODES[mode]
        args = ["--data", *manifest["files"], "--backend", "codex", "--numeric-mode", "direct", "--view", view,
                "--opaque-case-ids", "--model", conditions[name], "--effort", manifest["effort"]]
        for flag, key in (("seed", "seed"), ("batch-size", "batch_size"), ("workers", "workers"), ("timeout", "timeout_seconds")):
            if manifest[key] is not None:
                args.extend([f"--{flag}", str(manifest[key])])
        if verdict_only:
            args.append("--verdict-only")
        plans[name] = len(manifest["prompt_sha256"][mode]), args
    return execute_conditions(directory, cap, parallel_conditions, plans)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--pro-cap", type=int, required=True)
    parser.add_argument("--parallel-conditions", type=int, default=3, choices=(1, 2, 3))
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    try:
        result = run(args.directory, args.pro_cap, args.only, args.parallel_conditions)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(result, indent=2), flush=True)
    raise SystemExit(1 if any(result.values()) else 0)
