"""Summarize the frozen study, preserving planned denominators and run failures."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from comparison_bench.study import _config_and_rows, paired_results


FORMAL_CONDITIONS = (
    "luna-direct", "sol-direct", "terra-direct",
    "luna-program", "sol-program", "luna-question-only",
)
CONTRASTS = (
    ("luna-direct", "sol-direct", "strict", "primary_model"),
    ("luna-direct", "luna-program", "calculable", "primary_method"),
    ("luna-direct", "terra-direct", "strict", "secondary_model"),
    ("terra-direct", "sol-direct", "strict", "secondary_model"),
    ("sol-direct", "sol-program", "strict", "secondary_program"),
    ("luna-direct", "luna-program", "strict", "secondary_program"),
    ("luna-question-only", "luna-direct", "verdict", "evidence_diagnostic"),
)


def cohort_rows(rows, subset):
    for case_id, row in sorted(rows.items()):
        wdi = case_id.startswith("wdi-")
        if subset == "all" or (subset == "wdi" and wdi) or (subset == "authored" and not wdi):
            yield row


def run_record(directory, subset):
    config, all_rows = _config_and_rows(directory)
    rows = list(cohort_rows(all_rows, subset))
    evaluated = [r for r in rows if "execution_error" not in r]
    eligible = [r for r in evaluated if r["score"].get("has_calculable_target")]
    strict = [r for r in evaluated if "strict_pass" in r["score"]]
    planned_rows = {case_id: {} for case_id in config["case_ids"]}
    total = sum(1 for _ in cohort_rows(planned_rows, subset))
    error_checks = Counter(
        check for row in evaluated for check, passes in row["score"]["checks"].items() if not passes
    )
    support = [
        row for row in eligible if row["score"]["checks"]["numeric_result"]
        and not row["score"]["checks"]["verdict"]
    ]
    usage = Counter()
    transport_history = sorted((directory / "transport-history").glob("*.json"))
    if subset == "all":
        for path in sorted(directory.glob("call-*.json")) + transport_history:
            packet = json.loads(path.read_text(encoding="utf-8"))
            for key, value in (packet.get("model_metadata", {}).get("usage") or {}).items():
                if type(value) is int:
                    usage[key] += value
    confusion = {}
    by_family = {}
    for row in evaluated:
        score = row["score"]
        label_counts = confusion.setdefault(score["gold_verdict"], Counter())
        label_counts[score["predicted_verdict"]] += 1
        family_counts = by_family.setdefault(row["family"], Counter())
        family_counts["evaluated"] += 1
        family_counts["verdict_correct"] += score["checks"]["verdict"]
        if "strict_pass" in score:
            family_counts["strict_pass"] += score["strict_pass"]
    check_counts = {}
    for row in evaluated:
        for check, passes in row["score"]["checks"].items():
            counts = check_counts.setdefault(check, Counter())
            counts["eligible"] += 1
            counts["correct"] += passes
    null = [
        row for row in evaluated if "numeric_result" in row["score"]["checks"]
        and not row["score"].get("has_calculable_target")
    ]
    return {
        "cohort": subset,
        "condition": directory.name,
        "model": config["model"],
        "numeric_mode": config["numeric_mode"],
        "view": config["view"],
        "batch_size": config["batch_size"],
        "planned": total,
        "attempted": len(rows),
        "evaluated": len(evaluated),
        "transport_errors": len(rows)-len(evaluated),
        "unattempted": total-len(rows),
        "archived_transport_attempts": len(transport_history) if subset == "all" else None,
        "parse_errors": sum("parse_error" in row for row in evaluated),
        "tool_policy_violations": sum("model_violation" in row for row in evaluated),
        "verdict_correct": sum(row["score"]["checks"]["verdict"] for row in evaluated),
        "strict_pass": sum(row["score"]["strict_pass"] for row in strict) if strict else None,
        "verdict_and_repair": sum(row["score"]["verdict_and_repair"] for row in strict) if strict else None,
        "calculable": len(eligible),
        "numeric_correct": sum(row["score"]["checks"]["numeric_result"] for row in eligible),
        "null_targets": len(null),
        "correct_null": sum(row["score"]["checks"]["numeric_result"] for row in null),
        "checks": check_counts,
        "confusion": confusion,
        "family": by_family,
        "correct_number_wrong_verdict_ids": [row["id"] for row in support],
        "failed_checks": dict(error_checks),
        "reported_usage_across_attempts": dict(usage),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    root = args.study
    manifest = root / "freeze.json"
    completed = {
        name: root / name for name in FORMAL_CONDITIONS if (root / name / "summary.json").is_file()
    }
    incomplete = sorted(set(FORMAL_CONDITIONS) - completed.keys())
    if args.require_complete and incomplete:
        parser.error("Missing completed conditions: " + ", ".join(incomplete))
    records = [
        run_record(path, subset)
        for path in completed.values()
        for subset in ("authored", "wdi", "all")
    ]
    contrasts = []
    for left,right,metric,role in CONTRASTS:
        if left not in completed or right not in completed:
            continue
        value = paired_results(completed[left], completed[right], metric, "authored")
        contrasts.append({"left_condition": left, "right_condition": right, "role": role, **value})
    data={
        "manifest_sha256":sha256(manifest.read_bytes()).hexdigest(),
        "completed_conditions":sorted(completed),
        "incomplete_conditions": incomplete,
        "conditions":records,
        "paired_authored_cohort":contrasts,
    }
    (root/"analysis.json").write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    if records:
        columns = [
            key for key, value in records[0].items() if not isinstance(value, (list, dict))
        ]
        with (root/"analysis.csv").open("w",encoding="utf-8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=columns,extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)
    print(json.dumps({"completed_conditions":sorted(completed),"records":len(records),"contrasts":len(contrasts)},indent=2))


if __name__=="__main__":
    main()
