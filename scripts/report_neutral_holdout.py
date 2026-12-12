"""Verify saved requests and summarize the frozen neutral-wording holdout."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import sys


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from comparison_bench.dataset import load_cases, prompt_for_batch
from comparison_bench.study import _config_and_rows, paired_results


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(condition, data, freeze, cases, model, view):
    if not (condition / "summary.json").is_file():
        raise ValueError(f"{condition.name} has not completed.")
    config, rows = _config_and_rows(condition)
    checks = {
        "model": model, "view": view, "numeric_mode": "direct", "batch_size": freeze["batch_size"],
        "seed": freeze["seed"], "effort": freeze["reasoning_effort"],
        "prompt_protocol": "measurements-v4-opaque-ids", "case_ids": [case["id"] for case in cases],
    }
    if any(config.get(key) != value for key, value in checks.items()):
        raise ValueError(f"{condition.name} differs from the registered settings.")
    if list(config["source_hashes"].values()) != [sha256(data.read_bytes()).hexdigest()]:
        raise ValueError(f"{condition.name} differs from the frozen data.")
    size = freeze["batch_size"]
    seen = 0
    for index, wanted in enumerate(freeze["prompt_sha256"][view], start=1):
        selected = cases[(index - 1) * size:index * size]
        expected = prompt_for_batch(selected, view, opaque_case_ids=True)
        if sha256(expected.encode()).hexdigest() != wanted:
            raise ValueError(f"Reconstructed batch {index} differs from the registered prompt.")
        path = condition / f"call-{index:03d}.json"
        if not path.exists():
            continue
        packet = read(path)
        if packet["prompt"] != expected or packet["cases"] != [case["id"] for case in selected]:
            raise ValueError(f"{path} changes the registered cases or prompt.")
        seen += 1
    summary = read(condition / "summary.json")
    if len(rows) != summary["attempted"] or summary["planned_cases"] != len(cases):
        raise ValueError(f"{condition.name} summary disagrees with recorded coverage.")
    summary["verified_prompts"] = seen
    return summary


def report(runs):
    data = PROJECT / "comparison_bench/data/neutral_holdout/cases.jsonl"
    freeze = read(data.with_name("freeze.json"))
    if sha256(data.read_bytes()).hexdigest() != freeze["data_sha256"]:
        raise ValueError("Held-out cases differ from the freeze.")
    cases = load_cases([data])
    random.Random(freeze["seed"]).shuffle(cases)
    conditions = {
        f"{label}-{view}": verify(runs / f"{label}-{view}", data, freeze, cases, model, view)
        for label, model in (("luna", "gpt-6-luna"), ("sol", "gpt-6.2-sol"))
        for view in ("full", "question-only")
    }
    contrasts = {
        "sol_minus_luna_strict": paired_results(runs / "luna-full", runs / "sol-full", "strict"),
        **{f"{label}_full_minus_question_only_verdict": paired_results(
            runs / f"{label}-question-only", runs / f"{label}-full", "verdict"
        ) for label in ("luna", "sol")},
    }
    return {"version": freeze["version"], "conditions": conditions, "registered_contrasts": contrasts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(report(args.runs), indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
