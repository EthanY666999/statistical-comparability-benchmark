"""Compare case-level predictions with matching case order and batch grouping."""

import json
from pathlib import Path


def _load(directory):
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    rows = {}
    for path in sorted(directory.glob("call-*.json")):
        packet = json.loads(path.read_text(encoding="utf-8"))
        for row in packet["rows"]:
            case_id = row["id"]
            if case_id in rows:
                raise ValueError(f"Duplicate case {case_id!r} in {directory}.")
            rows[case_id] = row
    return config, rows


def compare_runs(left: Path, right: Path):
    left_config, left_rows = _load(left)
    right_config, right_rows = _load(right)
    expected = left_config["case_ids"]
    if expected != right_config["case_ids"] or left_config["batch_size"] != right_config["batch_size"]:
        raise ValueError("Compared runs must use the same case order and batch size.")
    if left_config.get("prompt_protocol") != right_config.get("prompt_protocol"):
        raise ValueError("Compared runs must use the same prompt protocol revision.")
    transitions = {"both_correct": 0, "left_only": 0, "right_only": 0, "neither": 0}
    per_family = {}
    common = 0
    for case_id in expected:
        a, b = left_rows.get(case_id), right_rows.get(case_id)
        if a is None or b is None or "execution_error" in a or "execution_error" in b:
            continue
        if a["family"] != b["family"] or a["score"]["gold_verdict"] != b["score"]["gold_verdict"]:
            raise ValueError(f"Case {case_id!r} differs by gold label or source family.")
        common += 1
        left_correct, right_correct = (row["score"]["checks"]["verdict"] for row in (a, b))
        index = 2 * left_correct + right_correct
        transitions[("neither", "right_only", "left_only", "both_correct")[index]] += 1
        group = per_family.setdefault(a["family"], {"common_cases": 0, "left_correct": 0, "right_correct": 0})
        group["common_cases"] += 1
        group["left_correct"] += int(left_correct)
        group["right_correct"] += int(right_correct)
    return {
        "planned_cases": len(expected),
        "common_evaluated": common,
        "incomplete_pairs": len(expected) - common,
        "batch_size": left_config["batch_size"],
        "left": {"view": left_config["view"], "model": left_config["model"]},
        "right": {"view": right_config["view"], "model": right_config["model"]},
        "verdict_transitions": transitions,
        "right_minus_left_accuracy_common": (
            (transitions["right_only"] - transitions["left_only"]) / common if common else None
        ),
        "by_family": per_family,
    }
