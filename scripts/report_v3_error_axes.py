"""Replay direct results and summarize agent-coded error axes on frozen invalid proposals."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

from report_v3_direct_coverage import COHORTS, PROJECT, cohort_context, counts, digest
from report_v3_direct_pairs import NO_RESPONSE, SOL62, paired_metric, verified_conditions


AXES = {
    "population_coverage", "denominator_exposure", "vintage_time", "units_dimension",
    "concept_definition", "compound", "operation_only",
}


def read_axes(paths, case_ids):
    axes = {}
    fingerprints = {}
    for path in paths:
        raw = path.read_bytes()
        fingerprints[str(path)] = digest(raw)
        for line in raw.decode("utf-8").splitlines():
            row = json.loads(line)
            cid, axis = row["case_id"], row["primary_axis"]
            if cid not in case_ids or cid in axes or axis not in AXES or not row["reason"].strip():
                raise ValueError(f"{path}: invalid or repeated audit record for {cid}.")
            if not set(row["secondary_axes"]).issubset(AXES - {"compound", axis}):
                raise ValueError(f"{path}: unknown or repeated primary axis among the secondary axes for {cid}.")
            axes[cid] = axis
    if case_ids != axes.keys():
        raise ValueError(f"Missing or unexpected cases in the axis audit: {sorted(case_ids - axes.keys())}")
    return axes, fingerprints


def report(exchange, api_root, axis_paths):
    cohorts = [cohort_context(name, exchange) for name in COHORTS]
    invalid = [(cohort.name, case) for cohort in cohorts for case in cohort.cases if case["gold"]["verdict"] == "invalid"]
    axes, fingerprints = read_axes(axis_paths, {case["id"] for _, case in invalid})
    verified, errors = verified_conditions(cohorts, exchange, api_root)
    by_axis = defaultdict(list)
    for cohort, case in invalid:
        by_axis[axes[case["id"]]].append((cohort, case))
    model_names = list(next(iter(verified.values())))
    results = {}
    for axis, entries in sorted(by_axis.items()):
        cases = [case for _, case in entries]
        rows = {
            model: {case["id"]: verified[cohort][model].rows.get(case["id"], NO_RESPONSE) for cohort, case in entries}
            for model in model_names
        }
        comparison = [(cohort, case, rows[SOL62][case["id"]], rows["gpt-6-luna"][case["id"]])
                      for cohort, case in entries]
        results[axis] = {
            "case_count": len(entries), "source_products": len({case["family"] for case in cases}),
            "by_cohort": dict(Counter(cohort for cohort, _ in entries)),
            "models": {model: counts(cases, observations) for model, observations in rows.items()},
            "sol62_vs_luna_exploratory": paired_metric(comparison, "strict", 5000, 113),
        }
    return {
        "as_of_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "labels": "Agent-reviewed diagnostic categories applied to frozen invalid references.",
        "count": len(invalid), "axis_sha256": fingerprints,
        "cross_route_interpretation": "The providers use different execution protocols.",
        "integrity_errors": errors, "primary_axes": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exchange", type=Path, default=PROJECT.with_name(PROJECT.name + "-claude-exchange"))
    parser.add_argument("--api-root", type=Path, default=PROJECT / "runs/comparison-ai-galaxy-v3")
    parser.add_argument("--axes", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    try:
        result = report(args.exchange.resolve(), args.api_root.resolve(), args.axes)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"error: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    raise SystemExit(bool(result["integrity_errors"]))
