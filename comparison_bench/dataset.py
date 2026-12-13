"""Dataset validation and prompt rendering."""

import hashlib
import json
from decimal import Decimal, InvalidOperation
from urllib.parse import urlsplit

from .formula import CONSTANTS, OPERATIONS
from .transport import parse_answer


VERDICTS = ("valid", "invalid", "insufficient")
REPAIRS = (
    "none",
    "harmonize_definition",
    "use_common_basis",
    "convert_units",
    "correct_operation",
    "seek_metadata",
    "use_published_aggregate",
)


def _keys(obj, required, context):
    if not isinstance(obj, dict) or set(obj) != set(required):
        raise ValueError(f"{context} must contain exactly {', '.join(required)}.")


def _text(value, context):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} must be a nonempty string.")


def _validate(case):
    case_fields = ("id", "family", "question", "evidence", "gold", "annotation_note")
    if isinstance(case, dict):
        case_fields += tuple(field for field in ("numeric_target", "measurements") if field in case)
    _keys(case, case_fields, "case")
    for field in ("id", "family", "question", "annotation_note"):
        _text(case[field], field)
    if case.get("numeric_target") is not None:
        _text(case["numeric_target"], "numeric_target")
    if not isinstance(case["evidence"], list) or not case["evidence"]:
        raise ValueError("evidence must be a nonempty list.")
    ids = set()
    for item in case["evidence"]:
        _keys(item, ("id", "text", "url"), "evidence item")
        for field in ("id", "text", "url"):
            _text(item[field], f"evidence {field}")
        if item["id"] in ids:
            raise ValueError(f"Duplicate evidence ID {item['id']!r}.")
        if urlsplit(item["url"]).scheme != "https" or not urlsplit(item["url"]).hostname:
            raise ValueError("Evidence must have a public HTTPS source.")
        ids.add(item["id"])

    measurements = case.get("measurements", [])
    if not isinstance(measurements, list):
        raise ValueError("measurements must be a list.")
    measurement_ids = set()
    for item in measurements:
        fields = ("id", "evidence_id", "value", "unit", "meaning")
        _keys(item, fields, "measurement")
        for field in fields:
            _text(item[field], f"measurement {field}")
        if item["id"] in measurement_ids or item["evidence_id"] not in ids:
            raise ValueError("Measurement repeats an ID or cites missing evidence.")
        try:
            number = Decimal(item["value"])
        except InvalidOperation as exc:
            raise ValueError("Measurement value must be a decimal string.") from exc
        if not number.is_finite() or (number and abs(number.adjusted()) > 40):
            raise ValueError("A measurement must be finite and within the numeric range.")
        measurement_ids.add(item["id"])

    gold = case["gold"]
    gold_fields = ("verdict", "required_evidence_groups", "repair")
    optional_fields = ("numeric_result", "optional_evidence_ids", "repair_alternatives")
    if isinstance(gold, dict):
        gold_fields += tuple(field for field in optional_fields if field in gold)
    _keys(gold, gold_fields, "gold")
    if gold["verdict"] not in VERDICTS or gold["repair"] not in REPAIRS:
        raise ValueError("Gold verdict or repair is outside its vocabulary.")
    allowed = {
        "valid": {"none"},
        "invalid": set(REPAIRS) - {"none", "seek_metadata"},
        "insufficient": {"seek_metadata"},
    }
    if gold["repair"] not in allowed[gold["verdict"]]:
        raise ValueError("Gold repair conflicts with verdict.")
    alternatives = gold.get("repair_alternatives", [])
    if not isinstance(alternatives, list) or not all(
        isinstance(item, str) and item in allowed[gold["verdict"]] for item in alternatives
    ):
        raise ValueError("Gold repair alternatives conflict with verdict.")
    extra_evidence = gold.get("optional_evidence_ids", [])
    if not isinstance(extra_evidence, list) or not all(
        isinstance(item, str) and item in ids for item in extra_evidence
    ):
        raise ValueError("Optional gold evidence cites an unknown item.")
    groups = gold["required_evidence_groups"]
    if not isinstance(groups, list) or not groups:
        raise ValueError("Gold evidence groups must be a nonempty list.")
    for group in groups:
        if not isinstance(group, list) or not group:
            raise ValueError("Each gold evidence group must be a nonempty list.")
        if not all(isinstance(item, str) and item in ids for item in group):
            raise ValueError("A gold evidence group cites an unknown item.")
        if len(group) != len(set(group)):
            raise ValueError("A gold evidence group repeats an item.")

    result = gold.get("numeric_result")
    if result is not None:
        if case.get("numeric_target") is None or gold["verdict"] == "insufficient":
            raise ValueError("A numeric answer requires an eligible numeric target.")
        _keys(result, ("value", "abs_tol"), "numeric_result")
        try:
            for field in ("value", "abs_tol"):
                _text(result[field], f"numeric_result.{field}")
            value, tolerance = Decimal(result["value"]), Decimal(result["abs_tol"])
        except InvalidOperation as exc:
            raise ValueError("Numeric result fields must be decimal strings.") from exc
        if not value.is_finite() or not tolerance.is_finite() or tolerance < 0:
            raise ValueError("Numeric results need a finite value and a nonnegative tolerance.")


def load_cases(paths, distractor_paths=()):
    cases = []
    by_id = {}
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    case = parse_answer(line)
                    _validate(case)
                    if case["id"] in by_id:
                        raise ValueError(f"Duplicate case ID {case['id']!r}.")
                except ValueError as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc
                cases.append(case)
                by_id[case["id"]] = case
    if not cases:
        raise ValueError("No evaluation cases were loaded.")
    for path in distractor_paths:
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    extra = parse_answer(line)
                    _keys(extra, ("id", "evidence"), "distractor entry")
                    _text(extra["id"], "distractor case id")
                    if extra["id"] not in by_id or not isinstance(extra["evidence"], list):
                        raise ValueError("Distractor case or evidence list is invalid.")
                    case = by_id[extra["id"]]
                    _validate({**case, "evidence": case["evidence"] + extra["evidence"]})
                    case["evidence"].extend(extra["evidence"])
                except ValueError as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc
    return cases


def evidence_aliases(case):
    def digest(item):
        return hashlib.sha256(f"{case['id']}\n{item['id']}".encode("utf-8")).digest()

    ordered = sorted(case["evidence"], key=digest)
    return {f"e{index:02d}": item for index, item in enumerate(ordered, start=1)}


def measurement_aliases(case):
    ordered = sorted(
        case.get("measurements", []),
        key=lambda item: hashlib.sha256(f"{case['id']}\nmeasurement\n{item['id']}".encode()).digest(),
    )
    return {f"m{index:02d}": item for index, item in enumerate(ordered, start=1)}


def _packet(case, view, include_numeric_target=True):
    context = {"proposed_analysis": case["question"]}
    if view == "full":
        context["source_excerpts"] = [
            {"id": alias, "text": item["text"]} for alias, item in evidence_aliases(case).items()
        ]
        if include_numeric_target and case.get("numeric_target") is not None:
            context["numeric_result_requested"] = case["numeric_target"]
        if "measurements" in case:
            excerpts = {item["id"]: alias for alias, item in evidence_aliases(case).items()}
            context["measurements"] = [
                {"id": alias, "evidence_id": excerpts[item["evidence_id"]],
                 "value": item["value"], "unit": item["unit"], "meaning": item["meaning"]}
                for alias, item in measurement_aliases(case).items()
            ]
    return context


def case_keys(cases, opaque=False):
    if opaque:
        return {f"q{index:02d}": case["id"] for index, case in enumerate(cases, start=1)}
    return {case["id"]: case["id"] for case in cases}


def prompt_for_batch(
    cases, view, numeric_mode="direct", opaque_case_ids=False, *, verdict_only=False, audit_checklist=False
):
    if verdict_only:
        purpose = (
            "Evaluate the proposed statistical analysis. Assume that published values were copied correctly. "
            "When excerpts are present, assess what they support. In the absence of excerpts, predict the "
            "full-evidence verdict from the proposed analysis and general statistical knowledge. "
            "Valid means supported for the stated interpretation. Invalid means the evidence establishes "
            "that the operation or interpretation is inappropriate. Insufficient means the evidence leaves "
            "the necessary comparability information unresolved. Do not search or use tools."
        )
        answer = 'Each case answer has exactly one field, "verdict", set to "valid", "invalid", or "insufficient".'
    elif view == "question-only":
        purpose = (
            "Predict the label a reviewer who has the source excerpts would give the statistical "
            "claim. The excerpts are intentionally withheld. Use the question and general "
            "statistical knowledge. Valid means supported for the stated interpretation; invalid "
            "means the operation or interpretation is inappropriate; insufficient means the "
            "reviewer would need additional comparability information. Do not use tools."
        )
        answer = 'Each case answer has exactly one field, "verdict", set to "valid", "invalid", or "insufficient".'
    else:
        purpose = (
            "Assess whether each specified statistical comparison or calculation is justified "
            "for the interpretation asked. Assume that reported numbers were copied correctly. "
            "Use only the supplied excerpts and ordinary arithmetic. Do not search or use tools."
        )
        if audit_checklist:
            purpose += (
                " Before answering, compare scope and definitions, populations and denominators, reference "
                "periods and vintages, units and price bases, and whether the proposed operation preserves the "
                "reported quantity. Identify the excerpt that settles each material question. If necessary "
                "information is absent, determine whether the proposed interpretation can still be evaluated."
            )
        answer = (
            "Each case answer has the following fields.\n"
            "- verdict: valid if the inference is supported, invalid if the excerpts establish "
            "that the inference is inappropriate as written, or insufficient if relevant "
            "comparability cannot be determined from the supplied information.\n"
            "- evidence_ids: a JSON array of the excerpt IDs that directly justify your verdict "
            "and, if applicable, the repair.\n"
            "- repair: none for a valid inference, seek_metadata if a matching statistic or "
            "necessary metadata is missing, or choose the action that addresses the main flaw: "
            "harmonize_definition (align population, measurement concept, or coverage), "
            "use_common_basis (align reference period or price/statistical basis), "
            "convert_units (ordinary numeric or currency conversion without changing the metric), "
            "correct_operation (use the appropriate calculation), use_published_aggregate (use "
            "the official aggregate when components cannot be combined as proposed).\n"
        )
        if numeric_mode == "program":
            operations = ", ".join(OPERATIONS)
            constants = ", ".join(CONSTANTS)
            answer += (
                "- formula: include only when numeric_result_requested is present. Write an "
                "arithmetic expression for the requested result or a repaired result, when "
                "available. Return null if the excerpts cannot establish that quantity. "
                'Use {"ref":"m01"} for a measured value, {"const":"100"} for a conversion, '
                'and {"op":"div","args":[{"ref":"m01"},{"ref":"m02"}]} for an operation. '
                f"Operations: {operations}. Constants: {constants}. For round, use a value "
                "then the number of decimal places. "
                "Use only measurement IDs in the packet and cite their corresponding evidence IDs."
            )
        else:
            answer += (
                "- result: include this field only when the case specifies numeric_result_requested. "
                "Return the numeric result as a JSON number in the specified units, using the "
                "repaired calculation when possible. Return null when the excerpts cannot determine "
                "that exact quantity."
            )
    if len(cases) == 1:
        shape = "Return exactly one JSON object containing the case answer."
        packet = _packet(cases[0], view, include_numeric_target=not verdict_only)
    else:
        shape = (
            "Return exactly one JSON object with one property for EVERY supplied case ID. "
            "Each property value is its case answer. Keep cases independent. "
            "Evidence IDs are local to each case."
        )
        packet = {
            key: _packet(case, view, include_numeric_target=not verdict_only)
            for key, case in zip(case_keys(cases, opaque_case_ids), cases)
        }
    return "\n\n".join((purpose, shape, answer, json.dumps(packet, ensure_ascii=False, indent=2))) + "\n"


def prompt_for(case, view):
    return prompt_for_batch([case], view)
