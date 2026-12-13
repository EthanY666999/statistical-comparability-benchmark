"""Report fixed-input V3 verdict and strict contrasts, with source and batch sensitivity."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import random
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comparison_bench.dataset import case_keys, evidence_aliases, load_cases, prompt_for_batch
from comparison_bench.metrics import score, score_program, summarize as score_summary
from comparison_bench.study import _config_and_rows, _interval
from comparison_bench.transport import parse_answer


MODELS = {"luna": "gpt-6-luna", "sol61": "gpt-6.1-sol", "sol62": "gpt-6.2-sol"}
MODES = {
    "joint-full": ("full", False, False),
    "joint-program": ("full", False, False),
    "joint-checklist": ("full", False, True),
    "verdict-full": ("full", True, False),
    "verdict-question-only": ("question-only", True, False),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def read_idle_run(path):
    """Prevent a replay from combining a stale summary with newly retried batches."""
    lock_path = path / ".run-lock"
    if not lock_path.is_file():
        yield True
        return
    with lock_path.open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True


def verify_configuration(config, files, sorted_cases, model, seed, mode, effort, batch):
    view, verdict_only, checklist = MODES[mode]
    protocol = "measurements-v4-opaque-ids"
    if verdict_only:
        protocol += "-matched-verdict-v3"
    if checklist:
        protocol += "-audit-checklist"
    expected = {
        "source_hashes": files, "case_ids": [case["id"] for case in sorted_cases],
        "model": model, "seed": seed, "view": view,
        "numeric_mode": "program" if mode == "joint-program" else "direct",
        "effort": effort, "batch_size": batch, "prompt_protocol": protocol, "backend": "codex",
    }
    mismatch = [name for name, value in expected.items() if config.get(name) != value]
    if mismatch:
        raise ValueError(f"Run differs from frozen matrix in {', '.join(mismatch)}.")


def replay_packet(packet, group, view, verdict_only, numeric_mode="direct"):
    """Decode the retained text and reconstruct each row under the frozen protocol."""
    answers, parse_failure = {}, None
    execution = packet.get("execution_error")
    tools = bool(packet.get("model_metadata", {}).get("tool_types"))
    if not execution and not tools:
        try:
            raw = parse_answer(packet["response"])
            if len(group) == 1:
                answers = {group[0]["id"]: raw}
            elif isinstance(raw, dict):
                aliases = case_keys(group, opaque=True)
                answers = {case_id: raw[key] for key, case_id in aliases.items() if key in raw}
            else:
                raise ValueError("Batch response must be keyed by case ID.")
        except ValueError as error:
            parse_failure = str(error)
    reconstructed = []
    for case in group:
        case_id = case["id"]
        answer = answers.get(case_id)
        if view == "full" and isinstance(answer, dict) and isinstance(answer.get("evidence_ids"), list):
            aliases = evidence_aliases(case)
            answer = {**answer, "evidence_ids": [
                (aliases[item]["id"] if item in aliases else None) if isinstance(item, str) else item
                for item in answer["evidence_ids"]
            ]}
        row = {
            "id": case_id, "family": case["family"], "call_id": packet["call_id"], "answer": answer,
            "score": score_program(case, answer) if numeric_mode == "program"
            else score(case, answer, "question-only" if verdict_only else view),
        }
        if execution:
            row["execution_error"] = execution
        if parse_failure:
            row["parse_error"] = parse_failure
        elif not execution and not tools and case_id not in answers:
            row["parse_error"] = "The batch response omitted this case."
        if tools:
            row["model_violation"] = "The model invoked tools in a closed-evidence run."
        reconstructed.append(row)
    return reconstructed


def verify_records(path, sorted_cases, rows, mode, batch, prompt_hashes=None, *, model=None, effort=None):
    view, verdict_only, checklist = MODES[mode]
    numeric_mode = "program" if mode == "joint-program" else "direct"
    recorded = 0
    for offset in range(0, len(sorted_cases), batch):
        index = offset // batch + 1
        file = path / f"call-{index:03d}.json"
        if not file.exists():
            continue
        group = sorted_cases[offset:offset + batch]
        expected = prompt_for_batch(group, view, numeric_mode, opaque_case_ids=True, verdict_only=verdict_only,
                                    audit_checklist=checklist)
        packet = read(file)
        ids = [case["id"] for case in group]
        if packet["prompt"] != expected or packet["cases"] != ids or packet.get("backend") != "codex":
            raise ValueError(f"{file}: prompt or case order differs from the frozen condition.")
        if not packet.get("execution_error") and model is not None:
            metadata = packet.get("model_metadata", {})
            if (metadata.get("model"), metadata.get("effort")) != (model, effort):
                raise ValueError(f"{file}: the runner-reported request model or effort differs from the freeze.")
        if prompt_hashes is not None and sha256(expected.encode()).hexdigest() != prompt_hashes[index - 1]:
            raise ValueError(f"{file}: prompt does not match the preregistered fingerprint.")
        reconstructed = replay_packet(packet, group, view, verdict_only, numeric_mode)
        if reconstructed != [rows[cid] for cid in ids]:
            raise ValueError(f"{file}: raw response replay differs from the retained case rows.")
        recorded += 1
    if recorded != len(list(path.glob("call-*.json"))):
        raise ValueError(f"{path}: unexpected extra batch files.")
    return recorded


def summarize(rows, total, verified_prompts, view):
    evaluated = [row for row in rows.values() if "execution_error" not in row]
    check_counts = defaultdict(Counter)
    for row in evaluated:
        for name, outcome in row["score"]["checks"].items():
            check_counts[name]["evaluated"] += 1
            check_counts[name]["correct"] += int(outcome)
    strict = [row["score"]["strict_pass"] for row in evaluated if "strict_pass" in row["score"]]
    numeric = defaultdict(Counter)
    program = Counter()
    for row in evaluated:
        checks = row["score"]["checks"]
        if "numeric_result" in checks:
            target = "calculable" if row["score"]["has_calculable_target"] else "null"
            numeric[target]["evaluated"] += 1
            numeric[target]["correct"] += int(checks["numeric_result"])
            numeric[target]["correct_numeric_wrong_verdict"] += int(checks["numeric_result"] and not checks["verdict"])
            numeric[target]["correct_verdict_wrong_numeric"] += int(checks["verdict"] and not checks["numeric_result"])
        if "formula_valid" in checks:
            program["evaluated"] += 1
            program["parsed_rows"] += "parse_error" not in row
            program["valid_formulas"] += checks["formula_valid"]
            program["parse_failure"] += "parse_error" in row
            program["formula_failure_after_parse"] += "parse_error" not in row and not checks["formula_valid"]
            program["valid_formula_missing_citations"] += checks["formula_valid"] and not checks["formula_provenance"]
            program["valid_formula_wrong_result"] += checks["formula_valid"] and not checks["numeric_result"]
    published = score_summary(list(rows.values()), total, view)
    return {
        "planned": total, "attempted": len(rows), "evaluated": len(evaluated), "verified_prompts": verified_prompts,
        "execution_errors": len(rows) - len(evaluated),
        "not_attempted": total - len(rows),
        "parse_errors": sum("parse_error" in row for row in evaluated),
        "format_failures_excluding_parse": sum(
            not row["score"]["checks"]["format"] and "parse_error" not in row for row in evaluated
        ),
        "tool_policy_violations": sum("model_violation" in row for row in evaluated),
        "checks": check_counts, "strict_correct": sum(strict) if strict else None,
        "numeric_by_target": numeric, "formula_diagnostic": program, "verdict_confusion": published["confusion"],
        "verdict_macro_f1": published["verdict_macro_f1"],
    }


def insufficient_diagnostic(rows, cases, batch):
    counts = Counter(dict.fromkeys(("planned", "evaluated", "missing", "transport_failed",
                                   "unparsed", "invalid", "valid", "insufficient"), 0))
    joint = Counter()
    clusters, layouts = defaultdict(list), defaultdict(list)
    for index, case in enumerate(cases):
        if case["gold"]["verdict"] != "insufficient":
            continue
        counts["planned"] += 1
        row = rows.get(case["id"])
        if row is None:
            counts["missing"] += 1
            continue
        if "execution_error" in row:
            counts["transport_failed"] += 1
            continue
        counts["evaluated"] += 1
        predicted = row["score"]["predicted_verdict"]
        counts[predicted] += 1
        if predicted == "invalid" and not row["score"]["checks"]["format"]:
            counts["invalid_failed_format"] += 1
        signed_difference = int(predicted == "invalid") - int(predicted == "valid")
        clusters[case["family"]].append(signed_difference)
        layouts[index // batch].append(signed_difference)
        if ("numeric_result" in row["score"]["checks"] and case.get("numeric_target") is not None
                and case["gold"].get("numeric_result") is None):
            joint["evaluated_null_targets"] += 1
            if row["score"]["checks"]["numeric_result"]:
                joint["null_correct"] += 1
                joint["invalid_and_null_correct"] += predicted == "invalid"
                if predicted == "invalid" and row["score"]["checks"]["repair"]:
                    joint["invalid_with_null_and_correct_repair"] += 1

    n, available = counts["planned"], counts["evaluated"]
    inv, val = counts["invalid"], counts["valid"]
    unresolved = counts["missing"] + counts["transport_failed"] + counts["unparsed"]
    return {
        **counts,
        "invalid_rate_of_planned": inv / n if n else None,
        "invalid_rate_bounds_if_unavailable_predictions_unknown": [inv / n, (inv + unresolved) / n] if n else None,
        "invalid_minus_valid_rate_evaluated": (inv - val) / available if available else None,
        "invalid_minus_valid_rate_planned_unavailable_as_zero": (inv - val) / n if n else None,
        "products_evaluated": len(clusters), "request_layouts_evaluated": len(layouts),
        "signed_difference_product_95_interval": _interval(clusters, 5000, 113),
        "signed_difference_layout_95_interval": _interval(layouts, 5000, 113),
        "null_joint": dict(joint),
    }


def pair(left, right, cases, batch, metric, omit=(), only_label=None, parsed_only=False):
    counts = Counter({"both": 0, "left_only": 0, "right_only": 0, "neither": 0})
    by_product, by_batch = defaultdict(list), defaultdict(list)
    missing = transport = malformed = planned = planned_delta = 0

    def passed(row):
        if row is None or "execution_error" in row:
            return False
        if metric == "strict":
            return row["score"]["strict_pass"]
        key = "numeric_result" if metric == "calculable" else "verdict"
        return row["score"]["checks"][key]

    for index, case in enumerate(cases):
        cid = case["id"]
        if cid in omit or (only_label is not None and case["gold"]["verdict"] != only_label):
            continue
        if metric == "calculable" and case["gold"].get("numeric_result") is None:
            continue
        a, b = left.get(cid), right.get(cid)
        x, y = passed(a), passed(b)
        delta = int(y) - int(x)
        planned += 1
        planned_delta += delta
        if a is None or b is None:
            missing += 1
            continue
        if "execution_error" in a or "execution_error" in b:
            transport += 1
            continue
        if parsed_only and ("parse_error" in a or "parse_error" in b):
            malformed += 1
            continue
        counts[("neither", "right_only", "left_only", "both")[2 * x + y]] += 1
        by_product[case["family"]].append(delta)
        by_batch[index // batch].append(delta)
    n = sum(counts.values())
    discordant = counts["left_only"] + counts["right_only"]
    exact_p = min(1., 2 * sum(comb(discordant, i) for i in range(min(counts["left_only"], counts["right_only"]) + 1)) / (2**discordant))
    return {
        "planned": planned, "paired": n, "missing": missing, "execution_error_pairs": transport, "counts": dict(counts),
        "excluded_parse_failure_pairs": malformed,
        "right_minus_left": (counts["right_only"] - counts["left_only"]) / n if n else None,
        "right_minus_left_planned_missing_as_failed": planned_delta / planned if planned else None,
        "product_clusters": len(by_product), "product_cluster_95_interval": _interval(by_product, 5000, 113),
        "batch_clusters": len(by_batch), "batch_cluster_95_interval": _interval(by_batch, 5000, 113),
        "batch_interval_scope": "Sensitivity to shared prompt batches, separately from product resampling.",
        "case_level_mcnemar_exact_p_unadjusted_descriptive": exact_p if n else None,
    }


def report(directory, freeze_path, omit=(), prompt_freeze=None, program_freeze=None):
    freeze = read(freeze_path)
    files = freeze["files"]
    for relative, digest in files.items():
        if sha256(Path(relative).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen dataset file changed: {relative}.")
    cases = load_cases([Path(path) for path in files])
    if set(omit).difference(case["id"] for case in cases):
        raise ValueError("Requested sensitivity exclusion is absent from the cohort.")
    seed, batch = freeze["seed"], freeze["batch_size"]
    if seed is not None:
        random.Random(seed).shuffle(cases)
    if "case_ids_in_prompt_order" in freeze and [case["id"] for case in cases] != freeze["case_ids_in_prompt_order"]:
        raise ValueError("Case order differs from the freeze.")
    hashes = freeze.get("prompt_sha256", {})
    if prompt_freeze:
        matched = read(prompt_freeze)
        if matched["base_freeze_sha256"] != sha256(freeze_path.read_bytes()).hexdigest():
            raise ValueError("Matched-verdict fingerprint references a different dataset freeze.")
        hashes = {**hashes, **{f"verdict-{view}": values for view, values in matched["prompt_sha256"].items()}}
    if program_freeze:
        program = read(program_freeze)
        if program["base_freeze_sha256"] != sha256(freeze_path.read_bytes()).hexdigest():
            raise ValueError("Program fingerprint references a different base study.")
        hashes = {**hashes, "joint-program": program["prompt_sha256"]}
    configs = {f"{model}-{mode}": (provider, mode) for model, provider in MODELS.items() for mode in MODES}
    summaries, scored, in_progress = {}, {}, []
    for name, (model, mode) in configs.items():
        run = directory / name
        if not (run / "summary.json").is_file():
            continue
        with read_idle_run(run) as idle:
            if not idle:
                in_progress.append(name)
                continue
            config, rows = _config_and_rows(run)
            verify_configuration(config, files, cases, model, seed, mode, freeze["effort"], batch)
            seen = verify_records(run, cases, rows, mode, batch, hashes.get(mode),
                                  model=model, effort=freeze["effort"])
            view, verdict_only, _ = MODES[mode]
            score_view = "question-only" if verdict_only else view
            original = read(run / "summary.json")
            recomputed = score_summary(list(rows.values()), len(cases), score_view)
            if any(original.get(k) != v for k, v in recomputed.items()):
                raise ValueError(f"{run}: summary differs from the frozen production scorer.")
            summaries[name] = summarize(rows, len(cases), seen, score_view)
            summaries[name]["insufficient_diagnostic"] = insufficient_diagnostic(rows, cases, batch)
            scored[name] = rows
    contrast_specs = [
        (f"{m}-verdict-question-only", f"{m}-verdict-full", "verdict") for m in MODELS
    ] + [
        (f"{m}-joint-full", f"{m}-joint-checklist", "strict") for m in MODELS
    ] + [
        ("luna-joint-full", "sol62-joint-full", "strict"),
        ("sol61-joint-full", "sol62-joint-full", "strict"),
        ("luna-joint-full", "luna-joint-program", "calculable"),
    ]
    paired, sensitivity = {}, {}
    for left, right, metric in contrast_specs:
        if left in scored and right in scored:
            name = f"{right}_minus_{left}_{metric}"
            paired[name] = pair(scored[left], scored[right], cases, batch, metric)
            if omit:
                sensitivity[name] = pair(scored[left], scored[right], cases, batch, metric, omit)
    result = {"cases": len(cases), "conditions": summaries, "paired": paired, "in_progress": in_progress}
    if omit:
        result["exclusion_sensitivity"] = {"omitted_ids": list(omit), "paired": sensitivity}
    diagnostics = {}
    for model in MODELS:
        left, right = f"{model}-joint-full", f"{model}-verdict-full"
        if left in scored and right in scored:
            diagnostics[model] = {
                label: pair(scored[left], scored[right], cases, batch, "verdict",
                            only_label=label)
                for label in ("valid", "invalid", "insufficient")
            }
    result["exploratory_joint_to_verdict_only_by_gold"] = diagnostics
    if "luna-joint-full" in scored and "luna-joint-program" in scored:
        result["numeric_program_sensitivity_parsed_pairs"] = pair(
            scored["luna-joint-full"], scored["luna-joint-program"], cases, batch, "calculable", parsed_only=True,
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--freeze", required=True, type=Path)
    parser.add_argument("--prompt-freeze", type=Path)
    parser.add_argument("--program-freeze", type=Path)
    parser.add_argument("--sensitivity-omit", action="append", default=[])
    args = parser.parse_args()
    try:
        result = report(args.directory, args.freeze, args.sensitivity_omit, args.prompt_freeze, args.program_freeze)
        print(json.dumps(result, indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
