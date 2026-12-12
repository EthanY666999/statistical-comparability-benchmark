"""Freeze and execute the statistical-comparability validation matrix."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from .dataset import load_cases


CONDITIONS = {
    "luna-direct": ("codex", "gpt-6-luna", "full", "direct"),
    "terra-direct": ("codex", "gpt-6.1-terra", "full", "direct"),
    "sol-direct": ("codex", "gpt-6.2-sol", "full", "direct"),
    "luna-program": ("codex", "gpt-6-luna", "full", "program"),
    "sol-program": ("codex", "gpt-6.2-sol", "full", "program"),
    "luna-question-only": ("codex", "gpt-6-luna", "question-only", "direct"),
    "qwen-direct": ("local", "qwen2.5-7b-instruct-q4_k_m-00001-of-00002", "full", "direct"),
    "qwen-program": ("local", "qwen2.5-7b-instruct-q4_k_m-00001-of-00002", "full", "program"),
}
SEED = 20261213
BATCH_SIZE = 6
CODE = (
    "__main__.py", "dataset.py", "formula.py", "metrics.py", "models.py",
    "transport.py", "study.py", "experiment.py", "budget.py",
)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def freeze(args):
    data = sorted(Path("comparison_bench/data/validation").glob("*.jsonl"))
    development = list(args.development)
    cases = load_cases(data)
    if len(cases) < 120:
        raise ValueError("The validation plan calls for at least 120 cases.")
    development_families = {case["family"] for case in load_cases(development)}
    seen = {case["family"] for case in cases} & development_families
    if seen:
        raise ValueError(f"Source-product leakage between development and validation: {sorted(seen)}")
    if any("measurements" not in case for case in cases):
        raise ValueError("Every validation case needs an explicit measurement catalog.")
    path = args.output / "freeze.json"
    payload = {
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "data_sha256": {str(p): digest(p) for p in data},
        "development_sha256": {str(p): digest(p) for p in development},
        "scoring_and_runner_sha256": {
            **{f"comparison_bench/{item}": digest(f"comparison_bench/{item}") for item in CODE},
            "scripts/serve_mac.mjs": digest("scripts/serve_mac.mjs"),
        },
        "case_count": len(cases),
        "families": dict(sorted(Counter(case["family"] for case in cases).items())),
        "label_counts": dict(Counter(case["gold"]["verdict"] for case in cases)),
        "numeric_targets": sum(case.get("numeric_target") is not None for case in cases),
        "calculable_targets": sum(case["gold"].get("numeric_result") is not None for case in cases),
        "primary_cohort": "individually authored cases; WDI templates are a distinct transfer cohort",
        "primary_model_contrast": "sol-direct minus luna-direct strict pass rate",
        "primary_method_contrast": "luna-program minus luna-direct on calculable numeric targets",
        "source_cluster": "each source product family, with WDI pooled",
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "reasoning_effort": "low",
        "conditions": {name: list(spec) for name, spec in CONDITIONS.items()},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return {"manifest":str(path), "cases":len(cases), "families":len(payload["families"])}


def run(args):
    manifest = json.loads((args.output / "freeze.json").read_text(encoding="utf-8"))
    for key in ("data_sha256", "development_sha256", "scoring_and_runner_sha256"):
        changed = [p for p,h in manifest[key].items() if digest(p) != h]
        if changed:
            raise ValueError(f"The freeze fingerprint changed: {', '.join(changed)}")
    workers = 2
    batch = manifest["batch_size"]
    calls = (manifest["case_count"]+batch-1)//batch

    def execute(name):
        backend,model,view,mode=manifest["conditions"][name]
        directory=args.output/name
        log=args.output/f"{name}.log"
        command=[
            sys.executable, "-m", "comparison_bench", "run", "--data", *manifest["data_sha256"],
            "--backend", backend, "--model", model, "--view", view, "--numeric-mode", mode,
            "--batch-size", str(batch), "--seed", str(manifest["seed"]), "--effort", manifest["reasoning_effort"],
            "--output", str(directory), "--workers", str(workers if backend=="codex" else 1),
            "--max-calls", str(calls), "--pro-cap", str(args.pro_cap), "--timeout", "270",
            "--max-tokens", "1536",
        ]
        if args.ledger is not None:
            command.extend(["--ledger", str(args.ledger)])
        with log.open("a",encoding="utf-8") as stream:
            if (directory / "config.json").exists():
                command.append("--resume")
            status=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT).returncode
            if status==1 and (directory / "config.json").exists():
                if "--resume" not in command:
                    command.append("--resume")
                status=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT).returncode
        return name,status

    selected = list(dict.fromkeys(args.conditions))
    with ThreadPoolExecutor(max_workers=min(args.parallel,len(selected))) as pool:
        statuses = dict(pool.map(execute, selected))
    return statuses


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    save=commands.add_parser("freeze")
    save.add_argument("--output",type=Path,required=True)
    save.add_argument("--development",nargs="+",type=Path,required=True)
    execute=commands.add_parser("run")
    execute.add_argument("--output",type=Path,required=True)
    execute.add_argument("--conditions",nargs="+",choices=CONDITIONS,required=True)
    execute.add_argument("--parallel",type=int,choices=range(1,7),default=3)
    execute.add_argument("--pro-cap",type=int,default=240)
    execute.add_argument("--ledger",type=Path,help="Use the shared quota ledger when the code is in an isolated checkout.")
    args=parser.parse_args()
    try:
        result=freeze(args) if args.command=="freeze" else run(args)
    except (OSError,ValueError) as exc:
        parser.exit(2,f"error: {exc}\n")
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if args.command=="freeze" or not any(result.values()) else 1


if __name__=="__main__":
    sys.exit(main())
