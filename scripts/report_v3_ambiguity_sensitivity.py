"""Recompute the direct comparisons with audited cases excluded as a sensitivity."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from report_v3_direct_coverage import COHORTS, PROJECT, cohort_context, fail_if
from report_v3_direct_pairs import PAIRS, NO_RESPONSE, paired_metric, verified_conditions


AUDIT = PROJECT / "runs/comparison-v3-preparation/sol-shared-error-technical-audit.json"
CLEAR = "clear_verdict_ambiguity"
ARGUABLE = "arguable_rubric_ambiguity"
SUPPORTED = "reference_supported"


def report(audit_path, exchange, api_root):
    audit_raw = audit_path.read_bytes()
    audit = json.loads(audit_raw)
    cohorts = [cohort_context(name, exchange) for name in COHORTS]
    all_cases = {case["id"]: case for cohort in cohorts for case in cohort.cases}
    audited = {}
    for row in audit["cases"]:
        case_id = row["case_id"]
        case = all_cases[case_id]
        finding = row["review_finding"]
        fail_if(case_id in audited or finding not in {CLEAR, ARGUABLE, SUPPORTED}
                or case["family"] != row["product"] or case["gold"]["verdict"] != row["frozen_gold_verdict"],
                f"Audit record does not agree with the frozen case {case_id}.")
        audited[case_id] = finding
    fail_if(Counter(audited.values()) != audit["finding_counts"], "The audit inventory has changed.")
    conditions, errors = verified_conditions(cohorts, exchange, api_root)
    fail_if(bool(errors), f"The main replay has integrity errors: {errors}.")
    scenarios = {}
    for name, omit in (
        ("original_no_exclusions", set()),
        ("exclude_clear_verdict_ambiguity", {k for k, v in audited.items() if v == CLEAR}),
        ("exclude_clear_and_arguable_ambiguity", {k for k, v in audited.items() if v in {CLEAR, ARGUABLE}}),
    ):
        comparisons = {}
        for key, focal, comparator, tier in PAIRS:
            items = [
                (cohort.name, case, conditions[cohort.name][focal].rows.get(case["id"], NO_RESPONSE),
                 conditions[cohort.name][comparator].rows.get(case["id"], NO_RESPONSE))
                for cohort in cohorts for case in cohort.cases if case["id"] not in omit
            ]
            comparisons[key] = {
                "analysis_tier": tier, "planned": len(items),
                **{metric: paired_metric(items, metric, 5000, 113) for metric in ("strict", "verdict")},
            }
        scenarios[name] = {"excluded_ids": sorted(omit), "comparisons": comparisons}
    return {
        "technical_audit_sha256": sha256(audit_raw).hexdigest(),
        "scope": "Post-hoc exclusion on original raw replies and original frozen score rules. "
                 "The audit selected joint strict failures by two Sol models, so its finding rate and "
                 "the sensitivity are not representative estimates and provide no basis for relabeling.",
        "audit_case_count": len(audited),
        "scenarios": scenarios,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=AUDIT)
    parser.add_argument("--exchange", type=Path, default=PROJECT.with_name(PROJECT.name + "-claude-exchange"))
    parser.add_argument("--api-root", type=Path, default=PROJECT / "runs/comparison-ai-galaxy-v3")
    args = parser.parse_args()
    try:
        result = report(args.audit, args.exchange, args.api_root)
    except (OSError, TypeError, KeyError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
