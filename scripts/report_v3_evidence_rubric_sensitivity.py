"""Replay original GPT answers under narrow, audited evidence allowances."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from report_v3_direct_coverage import COHORTS, GPT_MODELS, PROJECT, cohort_context, digest, fail_if, gpt_coverage, read
from comparison_bench.__main__ import _reference
from comparison_bench.metrics import score


AUDIT_DIR = PROJECT / "runs/comparison-v3-preparation"
GATES = {"evidence_coverage", "evidence_precision"}
DEFAULT_AUDITS = [AUDIT_DIR / f"evidence-only-gates-audit-{suffix}.json" for suffix in ("a", "b")]


def load_audits(paths):
    reviewed, hashes = {}, {}
    for path in paths:
        raw = path.read_bytes()
        hashes[str(path)] = digest(raw)
        doc = json.loads(raw)
        for row in doc["cases"]:
            case_id = row["case_id"]
            fail_if(case_id in reviewed, f"Repeated review for {case_id}.")
            reviewed[case_id] = row.get("overlay") or {}
    return reviewed, hashes


def apply_overlay(case, overlay):
    fail_if(bool(set(overlay) - {"add_optional_ids", "extend_required_groups"}),
            f"Unexpected evidence overlay field for {case['id']}.")
    known = {item["id"] for item in case["evidence"]}
    gold = case["gold"]
    groups = [list(group) for group in gold["required_evidence_groups"]]
    for index, ids in overlay.get("extend_required_groups", {}).items():
        fail_if(not index.isdigit() or int(index) >= len(groups) or not isinstance(ids, list) or set(ids) - known,
                f"Invalid evidence group extension for {case['id']}.")
        groups[int(index)] = list(dict.fromkeys(groups[int(index)] + ids))
    optional = overlay.get("add_optional_ids", [])
    fail_if(not isinstance(optional, list) or bool(set(optional) - known), f"Unknown optional evidence in {case['id']}.")
    return {**case, "gold": {**gold, "required_evidence_groups": groups,
                             "optional_evidence_ids": list(dict.fromkeys(gold.get("optional_evidence_ids", []) + optional))}}


def report(exchange, audit_paths):
    reviewed, hashes = load_audits(audit_paths)
    actual_evidence_only = set()
    effects = defaultdict(list)
    original = dict.fromkeys(GPT_MODELS.values(), 0)
    coverage = dict.fromkeys(GPT_MODELS.values(), 0)
    cite_all_original = cite_all_revised = 0
    cite_all_new_passes = []
    for name in COHORTS:
        cohort = cohort_context(name, exchange)
        revised = {case["id"]: apply_overlay(case, reviewed[case["id"]]) for case in cohort.cases
                   if reviewed.get(case["id"])}
        for case in cohort.cases:
            answer = _reference(case, "full")
            answer["evidence_ids"] = [excerpt["id"] for excerpt in case["evidence"]]
            before = score(case, answer, "full")["strict_pass"]
            after = score(revised.get(case["id"], case), answer, "full")["strict_pass"]
            cite_all_original += before
            cite_all_revised += after
            if after and not before:
                cite_all_new_passes.append(case["id"])
        for alias, model in GPT_MODELS.items():
            condition = gpt_coverage(cohort, alias, model)
            for batch_id, batch in cohort.batches.items():
                packet = read(Path(condition.batches[batch_id]["source"]))
                answers = {row["id"]: row["answer"] for row in packet["rows"]}
                for case in batch["cases"]:
                    case_id = case["id"]
                    item = condition.rows[case_id]
                    fail_if(item.grade is None, f"An unparsed GPT case prevents all-outcome replay for {model}/{case_id}.")
                    before = item.grade
                    coverage[model] += 1
                    original[model] += before["strict_pass"]
                    failed = {key for key, value in before["checks"].items() if not value}
                    if failed and failed <= GATES:
                        actual_evidence_only.add(case_id)
                    if case_id not in revised:
                        continue
                    after = score(revised[case_id], answers[case_id], "full")
                    changed = {key for key, value in after["checks"].items() if value != before["checks"][key]}
                    fail_if(bool(changed - GATES) or any(not after["checks"][key] for key in changed),
                            f"An evidence-only allowance changed other or more restrictive scoring in {case_id}.")
                    if changed:
                        effects[model].append({"case_id": case_id, "cohort": name, "batch": batch_id,
                                               "changed_gates": sorted(changed), "strict_before": before["strict_pass"],
                                               "strict_after": after["strict_pass"]})
    fail_if(set(reviewed) != actual_evidence_only or set(coverage.values()) != {400},
            "The review differs from the 17 unique cases that failed only evidence, or a run is incomplete.")
    return {
        "scope": "Outcome-selected agent scorer sensitivity. Only narrowly justified alternative citations or "
                 "optional excerpts are added. Original responses, gold, and primary results are unchanged.",
        "audit_sha256": hashes, "reviewed_unique_cases": len(reviewed),
        "overlays": {case: rule for case, rule in reviewed.items() if rule},
        "oracle_cite_all": {"planned": 400, "strict_original": cite_all_original,
                            "strict_with_allowances": cite_all_revised, "new_pass_case_ids": cite_all_new_passes},
        "models": {model: {"planned_and_parsed": coverage[model], "strict_original": count,
                          "strict_with_evidence_allowances": count + sum(
                              item["strict_after"] - item["strict_before"] for item in effects[model]),
                          "affected_cases": effects[model]} for model, count in original.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audits", type=Path, nargs="+", default=DEFAULT_AUDITS)
    parser.add_argument("--exchange", type=Path, default=PROJECT.with_name(PROJECT.name + "-claude-exchange"))
    args = parser.parse_args()
    try:
        result = report(args.exchange.resolve(), args.audits)
    except (OSError, TypeError, ValueError, KeyError) as error:
        parser.exit(2, f"error: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
