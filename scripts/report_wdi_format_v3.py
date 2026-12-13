"""Audit WDI numerical failures and the paired single-case versus batched rerun."""

import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import sys


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from comparison_bench.dataset import load_cases
from comparison_bench.study import _config_and_rows


def value(row, program):
    if program:
        return row["score"].get("formula_trace", {}).get("value")
    answer = row.get("answer")
    return answer.get("result") if isinstance(answer, dict) else None


def classify(row, gold, program):
    if row is None:
        return "unattempted"
    if "execution_error" in row:
        return "execution_failure"
    if "parse_error" in row:
        return "parse_failure"
    checks = row["score"]["checks"]
    if not checks["format"]:
        return "scoring_format_failure"
    if checks["numeric_result"]:
        return "within_frozen_tolerance"
    raw = value(row, program)
    if raw is None or isinstance(raw, bool):
        return "no_numeric_value"
    try:
        supplied = Decimal(str(raw))
    except InvalidOperation:
        return "no_numeric_value"
    if not supplied.is_finite():
        return "no_numeric_value"
    wanted = Decimal(gold["value"])
    if abs(supplied - wanted) <= Decimal("0.05"):
        return "within_0.05_but_outside_frozen_tolerance"
    if supplied * wanted < 0:
        return "opposite_sign"
    return "other_numeric_deviation"


def summarize(config, rows, cases):
    statuses = {}
    templates = {}
    for cid, case in cases.items():
        gold = case["gold"].get("numeric_result")
        if gold is None:
            continue
        status = classify(rows.get(cid), gold, config["numeric_mode"] == "program")
        statuses[cid] = status
        templates.setdefault(case["family"], Counter())[status] += 1
    sampled = [rows[cid] for cid in cases if cid in rows]
    eligible = [rows[cid] for cid in statuses if cid in rows and "execution_error" not in rows[cid]]
    return {
        "planned_wdi": len(cases), "attempted_wdi": len(sampled),
        "transport_failures_wdi": sum("execution_error" in row for row in sampled),
        "parse_failures_wdi": sum("parse_error" in row for row in sampled),
        "scoring_format_failures_wdi": sum(
            "execution_error" not in row and not row["score"]["checks"]["format"] for row in sampled
        ),
        "scoring_format_failures_excluding_parse_wdi": sum(
            "execution_error" not in row and "parse_error" not in row and not row["score"]["checks"]["format"]
            for row in sampled
        ),
        "expression_failures_excluding_parse_wdi": sum(
            "execution_error" not in row and "parse_error" not in row
            and row["score"]["checks"].get("formula_valid") is False for row in sampled
        ),
        "calculable_numerically_correct": sum(row["score"]["checks"]["numeric_result"] for row in eligible),
        "calculable_wdi": len(statuses), "calculable_status_counts": dict(Counter(statuses.values())),
        "descriptive_by_template": {k: dict(v) for k, v in templates.items()},
    }


def rerun_comparison(batched, single, cases):
    left_config, left = batched
    right_config, right = single
    for key in ("case_ids", "source_hashes", "model", "effort", "view", "numeric_mode", "prompt_protocol"):
        if left_config.get(key) != right_config.get(key):
            raise ValueError(f"WDI reruns differ in {key}.")
    if (left_config["batch_size"], right_config["batch_size"]) != (6, 1):
        raise ValueError("Expected batch sizes six and one.")
    counts = Counter({"both": 0, "batched_only": 0, "single_only": 0, "neither": 0})
    unattempted = transport = 0
    for cid, case in cases.items():
        if case["gold"].get("numeric_result") is None:
            continue
        a, b = left.get(cid), right.get(cid)
        if a is None or b is None:
            unattempted += 1
        elif "execution_error" in a or "execution_error" in b:
            transport += 1
        else:
            av, bv = (row["score"]["checks"]["numeric_result"] for row in (a, b))
            counts[("neither", "single_only", "batched_only", "both")[2 * av + bv]] += 1
    n = sum(counts.values())
    return {
        "paired_calculable": n, "unattempted_pairs": unattempted, "transport_affected_pairs": transport,
        "paired_counts": dict(counts), "single_minus_batched": (counts["single_only"] - counts["batched_only"]) / n if n else None,
    }


def report(previous, new):
    cases = {c["id"]: c for c in load_cases([PROJECT / "comparison_bench/data/validation/wdi.jsonl"])}
    directories = {
        "v1_luna_direct": previous / "luna-direct",
        "v1_luna_program": previous / "luna-program",
        "wdi_only_batched": new / "luna-batched",
        "wdi_only_single": new / "luna-single",
    }
    available = {name: _config_and_rows(d) for name, d in directories.items() if (d / "summary.json").is_file()}
    comparison = None
    if "wdi_only_batched" in available and "wdi_only_single" in available:
        comparison = rerun_comparison(available["wdi_only_batched"], available["wdi_only_single"], cases)
    return {
        "completed": {name: summarize(config, rows, cases) for name, (config, rows) in available.items()},
        "pending": sorted(directories.keys() - available.keys()),
        "paired_rerun": comparison,
        "interpretation": "Descriptive single-provider transfer diagnosis. The 0.05 band is diagnostic and does not change scoring.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", required=True, type=Path)
    parser.add_argument("--reruns", required=True, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(report(args.previous, args.reruns), indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
