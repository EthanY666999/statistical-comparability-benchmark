"""Run supplemental GPT direct conditions against existing, unchanged V3 input freezes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comparison_bench.dataset import load_cases, prompt_for_batch
from run_v3_challenge import execute_conditions

SECONDARY_MODELS = {"terra": "gpt-6.1-terra", "sol61": "gpt-6.1-sol"}


def run(study, alias, cap):
    freeze_path = study / ("neutral-rewrite-freeze.json" if study.name.endswith("-neutral") else "freeze.json")
    raw = freeze_path.read_bytes()
    freeze = json.loads(raw)
    sources = freeze["files"]
    for path, digest in {**sources, **freeze.get("runner_sha256", {})}.items():
        if sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen source or runner file differs: {path}.")
    cases = load_cases([Path(path) for path in sources])
    seed, size = freeze["seed"], freeze["batch_size"]
    if seed is not None:
        random.Random(seed).shuffle(cases)
    prompt_hashes = [
        sha256(prompt_for_batch(cases[i:i + size], "full", "direct", opaque_case_ids=True).encode()).hexdigest()
        for i in range(0, len(cases), size)
    ]
    declared = freeze.get("prompt_sha256", {}).get("joint-full")
    if declared is None:
        declared = [
            sha256(json.loads((study / "luna-joint-full" / f"call-{i:03d}.json").read_bytes())["prompt"].encode()).hexdigest()
            for i in range(1, len(prompt_hashes) + 1)
        ]
    if prompt_hashes != declared:
        raise ValueError(f"{study}: supplemental prompts differ from the archived direct inputs.")
    name, model = f"{alias}-joint-full", SECONDARY_MODELS[alias]
    condition = {"base_freeze_sha256": sha256(raw).hexdigest(), "model": model, "view": "full",
                 "numeric_mode": "direct", "effort": freeze["effort"], "prompt_sha256": prompt_hashes}
    audit = study / f"{name}-supplemental-freeze.json"
    if audit.exists():
        if json.loads(audit.read_bytes()) != condition:
            raise ValueError(f"{audit}: supplemental protocol changed.")
    else:
        with audit.open("x", encoding="utf-8") as stream:
            json.dump(condition, stream, indent=2)
            stream.write("\n")
    options = ["--data", *sources, "--backend", "codex", "--model", model, "--view", "full",
               "--numeric-mode", "direct", "--opaque-case-ids", "--batch-size", str(size), "--workers", "1",
               "--effort", freeze["effort"], "--timeout", str(freeze.get("timeout_seconds", 270))]
    if seed is not None:
        options.extend(["--seed", str(seed)])
    return execute_conditions(study, cap, 1, {name: (len(prompt_hashes), options)})[name]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", type=Path, nargs="+")
    parser.add_argument("--model", choices=SECONDARY_MODELS, required=True)
    parser.add_argument("--pro-cap", type=int, required=True)
    args = parser.parse_args()
    results = {}
    for directory in args.studies:
        try:
            results[directory.name] = run(directory, args.model, args.pro_cap)
        except (OSError, ValueError) as error:
            results[directory.name] = str(error)
        print(directory.name, results[directory.name], flush=True)
    raise SystemExit(any(results.values()))
