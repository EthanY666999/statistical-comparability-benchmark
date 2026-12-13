"""Analyze paired V3 direct comparisons from independently verified local archives."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True

from report_v3_direct_coverage import (
    CLAUDE_MODELS, COHORTS, GLM_MODEL, GPT_MODELS, PROJECT, Condition, Observation,
    DEEPSEEK_MODEL as DEEPSEEK, QWEN_MODEL as QWEN,
    api_coverage, api_model_ids, claude_coverage, cohort_context, counts, fail_if, gpt_coverage,
)
from comparison_bench.study import _interval


SOL62 = "gpt-6.2-sol"
PAIRS = (
    ("sol62_vs_luna", SOL62, "gpt-6-luna", "primary_gpt"),
    ("sol62_vs_sol61", SOL62, "gpt-6.1-sol", "secondary_gpt"),
    ("sol62_vs_terra", SOL62, "gpt-6.1-terra", "secondary_gpt"),
    ("sol62_vs_sonnet", SOL62, "claude-sonnet-5-5", "exploratory_cross_route"),
    ("sol62_vs_opus", SOL62, "claude-opus-5-5", "exploratory_cross_route"),
    ("sol62_vs_deepseek", SOL62, DEEPSEEK, "exploratory_cross_route"),
    ("sol62_vs_qwen", SOL62, QWEN, "exploratory_cross_route"),
)
NO_RESPONSE = Observation("unsubmitted")
UNAVAILABLE = frozenset(("unsubmitted", "pending", "archive_still_writing", "unverified",
                         "transport_failure", "provider_failure"))
COVERAGE_FIELDS = (
    "planned", "attempted", "returned_text", "nonempty_assistant_text", "parsed", "transport_failed", "provider_failed",
    "parse_or_envelope_failed", "format_failed_after_parse", "model_policy_violations",
    "pending", "unsubmitted", "archive_still_writing", "unverified", "case_states",
)


def verified_conditions(cohorts, exchange, api_root, *, include_glm=False):
    by_cohort, errors = {}, []
    for cohort in cohorts:
        inputs = {model: (gpt_coverage, (cohort, alias, model)) for alias, model in GPT_MODELS.items()}
        inputs.update({model: (claude_coverage, (cohort, exchange, model)) for model in CLAUDE_MODELS})
        inputs.update({model: (api_coverage, (cohort, api_root, model)) for model in api_model_ids(include_glm)})
        conditions = {}
        for model, (verify, arguments) in inputs.items():
            try:
                conditions[model] = verify(*arguments)
            except (OSError, TypeError, KeyError, ValueError) as error:
                errors.append({"cohort": cohort.name, "model": model, "error": str(error)})
                conditions[model] = Condition("unverified", rows={
                    case["id"]: Observation("unverified") for case in cohort.cases
                })
        by_cohort[cohort.name] = conditions
    return by_cohort, errors


def has_response(observation):
    return observation.returned and observation.state not in UNAVAILABLE


def valid_format(observation):
    return has_response(observation) and bool(observation.grade and observation.grade["checks"]["format"])


def correct(observation, metric):
    if not valid_format(observation):
        return False
    grade = observation.grade
    if metric == "strict":
        return grade["strict_pass"]
    if metric == "verdict_and_repair":
        return grade["verdict_and_repair"]
    return grade["checks"][metric]


def strict_disagreement_breakdown(items):
    failures = {"focal_only": Counter(), "comparator_only": Counter()}
    omit_one = defaultdict(lambda: {"pairs": 0, "focal": 0, "comparator": 0})
    ignored_options = {
        "verdict": {"verdict"}, "repair": {"repair"}, "number": {"numeric_result"},
        "citations": {"evidence_coverage", "evidence_precision"},
    }
    for _, case, focal, comparator in items:
        if not (has_response(focal) and has_response(comparator)):
            continue
        a, b = (set(name for name, val in o.grade["checks"].items() if not val) if o.grade else {o.state}
                for o in (focal, comparator))
        if not a and b:
            failures["focal_only"][f"{case['gold']['verdict']} / {', '.join(sorted(b))}"] += 1
        if a and not b:
            failures["comparator_only"][f"{case['gold']['verdict']} / {', '.join(sorted(a))}"] += 1
        for label, omitted in ignored_options.items():
            row = omit_one[label]
            row["pairs"] += 1
            row["focal"] += not (a - omitted)
            row["comparator"] += not (b - omitted)
    return {"failure_sets_on_model_only_successes": {k: dict(v) for k, v in failures.items()},
            "strict_without_one_check_group_descriptive": dict(omit_one)}


def paired_metric(items, metric, reps, seed):
    labels = ("neither_passes", "comparator_only", "focal_only", "both_pass")
    paired = Counter(dict.fromkeys(labels, 0))
    clusters = defaultdict(list)
    changed = lower = upper = focal_total = comparator_total = 0
    for _, case, focal, comparator in items:
        focal_returned, comparator_returned = has_response(focal), has_response(comparator)
        f = int(correct(focal, metric))
        c = int(correct(comparator, metric))
        difference = f - c
        changed += difference
        focal_total += f
        comparator_total += c
        lower += difference - int(not comparator_returned)
        upper += difference + int(not focal_returned)
        if focal_returned and comparator_returned:
            paired[labels[2 * f + c]] += 1
            clusters[case["family"]].append(difference)

    matched, planned = sum(paired.values()), len(items)
    always_failed = None if not planned else changed / planned
    bounds = None if not planned else [lower / planned, upper / planned]
    cluster_sums = [(sum(values), len(values)) for values in clusters.values()]
    matched_difference = paired["focal_only"] - paired["comparator_only"]
    leave_one = [(matched_difference - value) / (matched - n) for value, n in cluster_sums if matched > n]
    return {
        "contingency": dict(paired),
        "focal_correct_matched": paired["both_pass"] + paired["focal_only"],
        "comparator_correct_matched": paired["both_pass"] + paired["comparator_only"],
        "focal_minus_comparator_matched": matched_difference / matched if matched else None,
        "source_product_clusters_matched": len(clusters),
        "source_product_cluster_95_interval_conditional_on_joint_returns": _interval(clusters, reps, seed),
        "equal_product_weight_matched_difference": (
            sum(total / n for total, n in cluster_sums) / len(cluster_sums) if cluster_sums else None),
        "matched_difference_range_leaving_one_product_out": [min(leave_one), max(leave_one)] if leave_one else None,
        "product_win_loss_tie_counts": {
            "focal_wins": sum(total > 0 for total, _ in cluster_sums),
            "comparator_wins": sum(total < 0 for total, _ in cluster_sums),
            "ties": sum(total == 0 for total, _ in cluster_sums),
        },
        "planned_missing_as_failure": {
            "denominator": planned,
            "focal_correct": focal_total,
            "comparator_correct": comparator_total,
            "focal_minus_comparator": always_failed,
        },
        "planned_difference_bounds_when_unavailable_are_unknown": bounds,
    }


def insufficient_diagnostic(items, reps, seed):
    summaries = defaultdict(Counter)
    error_records = []
    clusters = defaultdict(list)
    focal_misclassified, comparator_misclassified = 0, 0
    transitions = defaultdict(Counter)
    for cohort, case, focal, comparator in items:
        if case["gold"]["verdict"] != "insufficient":
            continue
        summary = summaries[case["family"]]
        summary["planned"] += 1
        if not (has_response(focal) and has_response(comparator)):
            continue
        summary["joint_returned"] += 1
        null_target = case.get("numeric_target") is not None and case["gold"].get("numeric_result") is None
        if null_target:
            summary["joint_returned_null_target"] += 1
        predictions = []
        for role, observation in (("focal", focal), ("comparator", comparator)):
            grade = observation.grade
            parsed = grade is not None
            format_ok = valid_format(observation)
            checks = grade["checks"] if parsed else {}
            raw_prediction = grade["predicted_verdict"] if parsed else None
            predicted = raw_prediction if format_ok else "unparsed_or_malformed"
            predictions.append(predicted)
            if raw_prediction != "invalid":
                continue
            if not format_ok:
                summary[f"{role}_invalid_in_malformed_answer"] += 1
                continue
            correct_null = null_target and checks.get("numeric_result", False)
            correct_repair = checks.get("repair", False)
            summary[f"{role}_invalid"] += 1
            summary[f"{role}_invalid_and_correct_null"] += int(correct_null)
            summary[f"{role}_invalid_and_correct_repair"] += int(correct_repair)
            summary[f"{role}_invalid_and_correct_null_and_repair"] += int(correct_null and correct_repair)
            error_records.append({"cohort": cohort, "case_id": case["id"], "source_product": case["family"],
                                  "model_role": role, "gold_verdict": "insufficient", "prediction": "invalid",
                                  "gold_repair": case["gold"]["repair"],
                                  "null_correct": bool(correct_null) if null_target else None,
                                  "repair_correct": bool(correct_repair)})
        transitions[predictions[0]][predictions[1]] += 1
        focal_invalid, comparator_invalid = (int(prediction == "invalid") for prediction in predictions)
        focal_misclassified += focal_invalid
        comparator_misclassified += comparator_invalid
        clusters[case["family"]].append(focal_invalid - comparator_invalid)

    fields = (
        "planned", "joint_returned", "joint_returned_null_target",
        *(f"{role}_{suffix}" for role in ("focal", "comparator") for suffix in (
            "invalid", "invalid_in_malformed_answer", "invalid_and_correct_null", "invalid_and_correct_repair",
            "invalid_and_correct_null_and_repair",
        )),
    )
    totals = sum(summaries.values(), Counter())
    matched = totals["joint_returned"]
    outcomes = ("valid", "invalid", "insufficient", "unparsed_or_malformed")
    return {
        "counts": {field: totals[field] for field in fields},
        "focal_rows_comparator_columns": {f: {c: transitions[f][c] for c in outcomes} for f in outcomes},
        "focal_minus_comparator_invalid_rate_on_joint_returns":
            (focal_misclassified - comparator_misclassified) / matched if matched else None,
        "source_product_clusters_matched": len(clusters),
        "source_product_cluster_95_interval_conditional_on_joint_returns": _interval(clusters, reps, seed),
        "by_source_product": {product: {field: result[field] for field in fields}
                              for product, result in sorted(summaries.items())},
        "misclassifications": error_records,
    }


def pair_scope(case_groups, condition_groups, focal_model, comparator_model, reps, seed):
    items = []
    routes = {"focal": {}, "comparator": {}}
    envelopes = Counter()
    for cohort, cases in case_groups.items():
        focal = condition_groups[cohort][focal_model]
        comparator = condition_groups[cohort][comparator_model]
        routes["focal"][cohort], routes["comparator"][cohort] = focal.name, comparator.name
        envelopes["focal"] += sum(bool(batch.get("envelope_error")) for batch in focal.batches.values())
        envelopes["comparator"] += sum(bool(batch.get("envelope_error")) for batch in comparator.batches.values())
        items.extend((cohort, case, focal.rows.get(case["id"], NO_RESPONSE),
                      comparator.rows.get(case["id"], NO_RESPONSE)) for case in cases)
    planned = len(items)
    matching = Counter()
    cases = []
    focal_rows, comparator_rows = {}, {}
    for _, case, focal, comparator in items:
        cases.append(case)
        focal_rows[case["id"]], comparator_rows[case["id"]] = focal, comparator
        f, c = has_response(focal), has_response(comparator)
        matching["joint_returned"] += f and c
        matching["joint_parsed"] += f and c and focal.grade is not None and comparator.grade is not None
        matching["joint_valid_format"] += valid_format(focal) and valid_format(comparator)
        matching["only_focal_returned"] += f and not c
        matching["only_comparator_returned"] += c and not f
        matching["neither_returned"] += not f and not c
        matching["at_least_one_transport_failure"] += "transport_failure" in (focal.state, comparator.state)
        matching["at_least_one_provider_failure"] += "provider_failure" in (focal.state, comparator.state)
    both_returned = matching["joint_returned"]
    left_coverage, right_coverage = counts(cases, focal_rows), counts(cases, comparator_rows)
    return {
        "planned_pairs": planned,
        "analysis_status": "all_planned_pairs_have_returned" if both_returned == planned else
        "partial_joint_return_descriptive_only" if both_returned else "no_joint_returns",
        "availability": dict(matching),
        "focal_coverage": {key: left_coverage[key] for key in COVERAGE_FIELDS},
        "comparator_coverage": {key: right_coverage[key] for key in COVERAGE_FIELDS},
        "archived_batches_with_envelope_errors": dict(envelopes),
        "execution_routes": routes,
        "gold_labels_planned": dict(sorted(Counter(case["gold"]["verdict"] for case in cases).items())),
        "metrics": {name: paired_metric(items, name, reps, seed)
                    for name in ("strict", "verdict", "verdict_and_repair")},
        "strict_disagreement_breakdown": strict_disagreement_breakdown(items),
        "gold_insufficient": insufficient_diagnostic(items, reps, seed),
    }


def gateway_common_cases(cohorts, conditions, reps, seed):
    models = (SOL62, QWEN, DEEPSEEK)
    groups = defaultdict(list)
    above_cap = {QWEN: [], DEEPSEEK: []}
    for cohort in cohorts:
        verified = conditions[cohort.name]
        for batch_id, batch in cohort.batches.items():
            for model, records in above_cap.items():
                detail = verified[model].batches.get(batch_id, {})
                if detail.get("completion_tokens_above_requested_cap"):
                    records.append({"cohort": cohort.name, "batch": batch_id,
                                    "stream": detail["request_stream"],
                                    "completion_tokens": detail["completion_tokens_reported"]})
            detail = verified[QWEN].batches.get(batch_id, {})
            stream = detail.get("request_stream")
            for case in batch["cases"]:
                observations = {m: verified[m].rows.get(case["id"], NO_RESPONSE) for m in models}
                if not all(has_response(row) for row in observations.values()):
                    continue
                framing = "stream" if stream is True else "nonstream" if stream is False else "unverified"
                groups[framing].append((cohort.name, case, observations))
                groups["all"].append((cohort.name, case, observations))
    sections = {}
    for label in ("all", "stream", "nonstream", "unverified"):
        items = groups[label]
        if not items:
            continue
        cases = [case for _, case, _ in items]
        common_format = [item for item in items if all(valid_format(row) for row in item[2].values())]
        pairs = {}
        for focal, comparator in ((QWEN, DEEPSEEK), (SOL62, QWEN), (SOL62, DEEPSEEK)):
            pairs[f"{focal}_vs_{comparator}"] = paired_metric(
                [(cohort, case, rows[focal], rows[comparator]) for cohort, case, rows in items],
                "strict", reps, seed)
        sections[label] = {
            "common_provider_return_cases": len(items),
            "all_three_valid_format_cases": len(common_format),
            "case_counts_by_cohort": dict(sorted(Counter(name for name, _, _ in items).items())),
            "case_counts_by_gold_verdict": dict(sorted(Counter(case["gold"]["verdict"] for case in cases).items())),
            "by_model": {m: counts(cases, {case["id"]: rows[m] for _, case, rows in items}) for m in models},
            "strict_correct_on_all_three_valid_format_cases": {
                m: sum(correct(rows[m], "strict") for _, _, rows in common_format) for m in models
            },
            "strict_pairing_on_common_returns": pairs,
        }
    return {
        "conditioning": "Same frozen cases with a returned assistant-content field from all three routes. "
                        "Empty content following a length stop counts as a protocol failure. "
                        "The format-valid subset conditions on outcomes and is descriptive.",
        "framing": "Framing is that of the selected Qwen request. "
                   "Different cases and cohorts received the two framings, so the strata are not a framing experiment.",
        "selected_api_batches_with_completion_tokens_above_requested_cap": above_cap,
        "sections": sections,
    }


def exact_envelope_sensitivity(cohorts, conditions, *, include_glm=False):
    """Compare retained scores with one batch-envelope rule without changing the frozen replay."""
    output = {}
    for model in (*GPT_MODELS.values(), *CLAUDE_MODELS, *api_model_ids(include_glm)):
        affected = []
        original_correct = returned = 0
        for cohort in cohorts:
            condition = conditions[cohort.name][model]
            case_counts = counts(cohort.cases, condition.rows)
            original_correct += case_counts["strict_correct"]
            returned += case_counts["returned_text"]
            for batch_id, detail in condition.batches.items():
                if not detail["envelope_error"]:
                    continue
                ids = cohort.batches[batch_id]["ids"]
                parsed = sum(condition.rows[case_id].grade is not None for case_id in ids)
                lost = sum(correct(condition.rows[case_id], "strict") for case_id in ids)
                affected.append({"cohort": cohort.name, "batch": batch_id, "cases": len(ids),
                                 "cases_parsed_under_route_rule": parsed, "strict_lost": lost})
        joint_rule_correct = original_correct - sum(batch["strict_lost"] for batch in affected)
        output[model] = {
            "planned": sum(len(c.cases) for c in cohorts), "returned_content_field_cases": returned,
            "strict_correct_under_frozen_route_rule": original_correct,
            "strict_correct_when_inexact_envelopes_fail_entire_batch": joint_rule_correct,
            "inexact_envelope_batches": affected,
        }
    return {"scope": "Recorded key-set mismatches in otherwise parsed batch envelopes. "
                     "Unparseable JSON already fails the whole batch under every route. "
                     "This sensitivity never reparses an original failure as a success.",
            "models": output}


def report(exchange, api_root, reps=5000, seed=113, *, include_glm=False):
    cohorts = [cohort_context(name, exchange) for name in COHORTS]
    cases = {cohort.name: cohort.cases for cohort in cohorts}
    condition_groups, errors = verified_conditions(cohorts, exchange, api_root, include_glm=include_glm)
    total = sum(map(len, cases.values()))
    fail_if(total != 400 or len({case["id"] for values in cases.values() for case in values}) != 400,
            "The planned matrix must contain 400 distinct cases.")
    comparisons = {}
    prospective = {name: values for name, values in cases.items() if name != "neutral"}
    optional_pairs = (("sol62_vs_glm", SOL62, GLM_MODEL, "exploratory_cross_route"),) if include_glm else ()
    for key, focal, comparator, tier in (*PAIRS, *optional_pairs):
        comparisons[key] = {
            "focal_model": focal, "comparator_model": comparator, "analysis_tier": tier,
            "pooled": pair_scope(cases, condition_groups, focal, comparator, reps, seed),
            "prospective_only": pair_scope(prospective, condition_groups, focal, comparator, reps, seed),
            "cohorts": {name: pair_scope({name: cases[name]}, condition_groups, focal, comparator, reps, seed)
                        for name in cases},
        }
    return {
        "as_of_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "design": {
            "planned_distinct_cases": total,
            "cohorts": {cohort.name: {"planned": len(cases[cohort.name]),
                                      "manifest_sha256": cohort.manifest_hash, "freeze_sha256": cohort.freeze_hash}
                        for cohort in cohorts},
            "matched_denominator": "The same planned item has a returned assistant-content field in both verified "
                                   "conditions, including empty content at a provider length stop.",
            "failure_handling": "Returned omissions, parse and format failures are scored as failures. "
                                "Transport or provider failures, pending, unsubmitted, and unverified rows lack an outcome. "
                                "GPT and Claude keep valid case rows when their verified replay permits partial envelopes. "
                                "The API route requires an exact batch envelope.",
            "planned_sensitivity": "Counts without available outcomes are assigned failure in one view. "
                                   "The accompanying bounds allow each unavailable outcome to be either success or failure.",
            "interval": "Percentile bootstrap of the paired difference on joint returns, resampling product families "
                        "with replacement and weighting retained cases equally. Fewer than two products yields null.",
            "bootstrap_replicates": reps, "bootstrap_seed": seed,
            "interpretation": "Partial results are descriptive for the joint-return subset. "
                              "The pooled mix includes rewritten, prospective and scale cohorts. "
                              "Cross-route effects include differences in harness and execution settings.",
        },
        "comparisons": comparisons,
        "gateway_gpt_common_case_diagnostic": gateway_common_cases(cohorts, condition_groups, reps, seed),
        "exact_envelope_sensitivity": exact_envelope_sensitivity(cohorts, condition_groups, include_glm=include_glm),
        "integrity_errors": errors,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exchange", type=Path, default=PROJECT.with_name(PROJECT.name + "-claude-exchange"))
    parser.add_argument("--api-root", type=Path, default=PROJECT / "runs" / "comparison-ai-galaxy-v3")
    parser.add_argument("--include-glm", action="store_true", help="Include the optional GLM 5.3 Flash comparison.")
    parser.add_argument("--replicates", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=113)
    args = parser.parse_args(argv)
    try:
        fail_if(args.replicates < 100, "Use at least 100 cluster resamples.")
        result = report(args.exchange.resolve(), args.api_root.resolve(), args.replicates, args.seed,
                        include_glm=args.include_glm)
    except (OSError, TypeError, KeyError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 2 if result["integrity_errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
