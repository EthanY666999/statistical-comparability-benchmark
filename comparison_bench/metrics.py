"""Deterministic grading with separate evidence and prediction metrics."""

from collections import Counter
from decimal import Decimal, DecimalException

from .dataset import REPAIRS, VERDICTS, measurement_aliases
from .formula import evaluate_formula


def _numeric_correct(answer, gold):
    if gold is None:
        return answer is None
    if type(answer) not in (int, float, Decimal):
        return False
    try:
        result = Decimal(str(answer))
        return result.is_finite() and abs(result - Decimal(gold["value"])) <= Decimal(gold["abs_tol"])
    except DecimalException:
        return False


def score(case, answer, view="full"):
    fields = answer if isinstance(answer, dict) else {}
    if view == "question-only":
        verdict = fields.get("verdict")
        shape = set(fields) == {"verdict"} and verdict in VERDICTS
        return {
            "checks": {"format": shape, "verdict": shape and verdict == case["gold"]["verdict"]},
            "gold_verdict": case["gold"]["verdict"],
            "predicted_verdict": verdict if shape else "unparsed",
        }
    submitted = fields.get("evidence_ids")
    permitted = {item["id"] for item in case["evidence"]}
    evidence_format = (
        isinstance(submitted, list)
        and all(isinstance(item, str) and item in permitted for item in submitted)
        and len(submitted) == len(set(submitted))
    )
    ids = set(submitted) if evidence_format else set()
    gold = case["gold"]
    groups = tuple(set(group) for group in gold["required_evidence_groups"])
    gold_ids = set(gold.get("optional_evidence_ids", [])).union(*groups)
    hits = sum(bool(group & ids) for group in groups)
    verdict = fields.get("verdict")
    repair = fields.get("repair")
    keys = {"verdict", "evidence_ids", "repair"}
    has_numeric_target = case.get("numeric_target") is not None
    if has_numeric_target:
        keys.add("result")
    valid_shape = (
        set(fields) == keys
        and verdict in VERDICTS
        and repair in REPAIRS
        and evidence_format
    )
    checks = {
        "format": valid_shape,
        "verdict": verdict == gold["verdict"],
        "repair": repair in (gold["repair"], *gold.get("repair_alternatives", [])),
        "evidence_coverage": hits == len(groups),
        "evidence_precision": evidence_format and bool(ids) and ids <= gold_ids,
    }
    if has_numeric_target:
        checks["numeric_result"] = (
            "result" in fields and _numeric_correct(fields["result"], gold.get("numeric_result"))
        )
    return {
        "checks": checks,
        "strict_pass": all(checks.values()),
        "verdict_and_repair": checks["verdict"] and checks["repair"],
        "evidence_group_recall": hits / len(groups),
        "gold_verdict": gold["verdict"],
        "predicted_verdict": verdict if verdict in VERDICTS else "unparsed",
        "has_calculable_target": has_numeric_target and gold.get("numeric_result") is not None,
    }


def _accuracy(rows, predicate):
    return sum(predicate(row) for row in rows) / len(rows) if rows else None


def score_program(case, answer):
    """Score the same target after executing an expression with cited input data."""
    if case.get("numeric_target") is None:
        return score(case, answer)
    fields = answer if isinstance(answer, dict) else {}
    mapped = dict(fields)
    expected = {"verdict", "evidence_ids", "repair", "formula"}
    valid_formula = set(fields) == expected
    trace = {"value": None, "input_evidence_ids": []}
    provenance = False
    mapped.pop("formula", None)
    mapped.pop("result", None)
    if valid_formula:
        try:
            measurements = measurement_aliases(case)
            result, references = evaluate_formula(fields["formula"], measurements)
            anchors = {measurements[key]["evidence_id"] for key in references}
            trace = {
                "value": str(result) if result is not None else None,
                "input_evidence_ids": sorted(anchors),
            }
            citations = fields.get("evidence_ids")
            provenance = (
                isinstance(citations, list)
                and all(isinstance(item, str) for item in citations)
                and anchors.issubset(citations)
            )
            mapped["result"] = result
        except ValueError as exc:
            valid_formula = False
            trace["error"] = str(exc)
    else:
        trace["error"] = "An expression answer must contain exactly verdict, evidence_ids, repair and formula."
    grade = score(case, mapped)
    grade["core_strict_pass"] = grade["strict_pass"]
    grade["checks"].update({"formula_valid": valid_formula, "formula_provenance": provenance})
    grade["strict_pass"] = all(grade["checks"].values())
    grade["formula_trace"] = trace
    return grade


def summarize(rows, planned, view):
    evaluated = [row for row in rows if "execution_error" not in row]
    labels = Counter(row["score"]["gold_verdict"] for row in evaluated)
    confusion = {label: Counter() for label in VERDICTS}
    by_family = {}
    for row in evaluated:
        result = row["score"]
        confusion[result["gold_verdict"]][result["predicted_verdict"]] += 1
        by_family.setdefault(row["family"], []).append(row)
    f1s = []
    for label in VERDICTS:
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in VERDICTS if other != label)
        fn = labels[label] - tp
        if labels[label]:
            f1s.append(2 * tp / (2 * tp + fp + fn))
    correct = sum(row["score"]["checks"]["verdict"] for row in evaluated)
    common = {
        "planned_cases": planned,
        "attempted": len(rows),
        "not_attempted": planned - len(rows),
        "evaluated": len(evaluated),
        "execution_errors": len(rows) - len(evaluated),
        "parse_errors": sum("parse_error" in row for row in evaluated),
        "model_policy_violations": sum("model_violation" in row for row in evaluated),
        "verdict_correct": correct,
        "verdict_accuracy_evaluated": correct / len(evaluated) if evaluated else None,
        "verdict_rate_planned": correct / planned if planned else None,
        "verdict_macro_f1": sum(f1s) / len(f1s) if f1s else None,
        "gold_label_counts": dict(labels),
        "confusion": {label: dict(row) for label, row in confusion.items()},
        "by_family": {
            family: {
                "n": len(items),
                "verdict_accuracy": _accuracy(items, lambda r: r["score"]["checks"]["verdict"]),
            }
            for family, items in sorted(by_family.items())
        },
    }
    if view == "question-only":
        common["metric_target"] = "agreement with the full-packet verdict"
        return common

    numeric = [row for row in evaluated if "numeric_result" in row["score"]["checks"]]
    calculable = [row for row in numeric if row["score"]["has_calculable_target"]]
    strict = sum(row["score"]["strict_pass"] for row in evaluated)
    program_rows = [row for row in numeric if "formula_valid" in row["score"]["checks"]]
    return {
        **common,
        "verdict_and_repair_accuracy": _accuracy(evaluated, lambda r: r["score"]["verdict_and_repair"]),
        "mean_evidence_group_recall": _accuracy(evaluated, lambda r: r["score"]["evidence_group_recall"]),
        "evidence_precision_pass_rate": _accuracy(evaluated, lambda r: r["score"]["checks"]["evidence_precision"]),
        "strict_correct": strict,
        "strict_pass_rate_evaluated": strict / len(evaluated) if evaluated else None,
        "strict_rate_planned": strict / planned if planned else None,
        "numeric_targets": len(numeric),
        "numeric_target_accuracy": _accuracy(numeric, lambda r: r["score"]["checks"]["numeric_result"]),
        "calculable_targets": len(calculable),
        "calculable_target_accuracy": _accuracy(
            calculable, lambda r: r["score"]["checks"]["numeric_result"]
        ),
        **({
            "formula_answers": len(program_rows),
            "expression_failures": sum(not row["score"]["checks"]["formula_valid"] for row in program_rows),
            "formula_provenance_pass_rate": _accuracy(
                program_rows, lambda row: row["score"]["checks"]["formula_provenance"]
            ),
        } if program_rows else {}),
    }
