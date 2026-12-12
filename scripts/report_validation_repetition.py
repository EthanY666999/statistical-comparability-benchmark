"""Audit fixed-batch repetition and optional case-ID masking in the formal validation study."""

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import random
import sys


MODELS = ("luna", "terra", "sol")
MATCHED_SETTINGS = ("prompt_protocol", "timeout_seconds", "local_output_token_cap")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(bytes_):
    return sha256(bytes_).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prompt_digest(prompt):
    return digest(prompt.encode("utf-8"))


def opaque_prompt(named, batch):
    instructions, separator, packet = named.rpartition("\n\n")
    require(separator and len(batch) >= 2, "Expected a multi-case JSON prompt envelope.")
    decoded = json.loads(packet)
    require(isinstance(decoded, dict) and list(decoded) == batch, "Named prompt does not match batch keys.")
    masked = {f"q{index:02d}": decoded[case_id] for index, case_id in enumerate(batch, start=1)}
    return instructions + separator + json.dumps(masked, ensure_ascii=False, indent=2) + "\n"


def verify_condition(run, config, condition, freeze):
    fields = ("backend", "model", "view", "numeric_mode")
    settings = dict(zip(fields, freeze["conditions"][condition]))
    settings.update(effort=freeze["reasoning_effort"], batch_size=freeze["batch_size"])
    for key, expected in settings.items():
        require(config[key] == expected, f"{run.name}: {key} differs from the frozen condition.")


def verify_subset_config(run, config, selection, input_path, input_digest, count):
    require(config["case_ids"] == selection and config["seed"] is None,
            f"{run.name}: expected preordered repeat input without reshuffling.")
    require(len(config["source_hashes"]) == 1 and all(
        Path(path).name == input_path.name and value == input_digest
        for path, value in config["source_hashes"].items()
    ), f"{run.name}: repetition input fingerprint differs.")
    require(config["expected_batches"] == count, f"{run.name}: configured batch count differs.")


def verify_plan(study):
    freeze = read_json(study / "freeze.json")
    plan = read_json(study / "repetition-plan.json")
    frozen = study / "frozen-code"
    for section in ("data_sha256", "scoring_and_runner_sha256"):
        for name, expected in freeze[section].items():
            require(digest((frozen / name).read_bytes()) == expected, f"Frozen file changed: {name}")

    sys.path.insert(0, str(frozen))
    from comparison_bench.dataset import load_cases, prompt_for_batch

    full = load_cases([frozen / name for name in freeze["data_sha256"]])
    cases = {case["id"]: case for case in full}
    order = [case["id"] for case in full]
    random.Random(freeze["seed"]).shuffle(order)
    require(len(order) == freeze["case_count"], "Frozen case count differs.")
    require(plan["source_run"] == "luna-direct", "Unexpected source for the batch plan.")
    require(digest(json.dumps(order).encode("utf-8")) == plan["original_case_order_sha256"],
            "The original seeded case order differs from the repetition plan.")
    size = freeze["batch_size"]
    require(plan["batch_size"] == size, "The repetition plan changes the frozen batch size.")
    positions = plan["batch_positions_zero_indexed"]
    require(positions and all(type(pos) is int and 0 <= pos < len(order) // size for pos in positions)
            and len(positions) == len(set(positions)), "The repetition plan needs distinct complete batches.")
    batches = [order[pos * size:(pos + 1) * size] for pos in positions]
    selection = [case_id for batch in batches for case_id in batch]
    require(selection == plan["case_ids"], "Planned case IDs differ from the selected original batches.")
    authored = sum(not case_id.startswith("wdi-") for case_id in selection)
    require(plan["cohort_composition"] == {"authored": authored, "wdi": len(selection) - authored},
            "The repetition cohort counts differ from its case IDs.")

    input_path = study / "repetition-input.jsonl"
    input_digest = digest(input_path.read_bytes())
    require(load_cases([input_path]) == [cases[case_id] for case_id in selection],
            "The repetition input differs from the frozen cases or their planned order.")
    prompts = [
        prompt_digest(prompt_for_batch([cases[case_id] for case_id in batch], "full", "direct"))
        for batch in batches
    ]
    require(prompts == plan["prompt_hashes"], "Frozen prompt digests differ from the repetition plan.")

    pairs = {}
    for name in MODELS:
        original, repeated = study / f"{name}-direct", study / f"repeat-{name}"
        old, new = (read_json(run / "config.json") for run in (original, repeated))
        for run, config in ((original, old), (repeated, new)):
            verify_condition(run, config, original.name, freeze)
        for key in MATCHED_SETTINGS:
            require(old[key] == new[key], f"{name}: original and repeated {key} differ.")
        require(old["case_ids"] == order and old["seed"] == freeze["seed"],
                f"{original.name}: case order or seed differs from the formal freeze.")
        require(old["source_hashes"] == freeze["data_sha256"],
                f"{original.name}: input fingerprints differ from the formal freeze.")
        verify_subset_config(repeated, new, selection, input_path, input_digest, len(batches))
        require(old["expected_batches"] == (len(order) + size - 1) // size,
                f"{name}: configured batch count differs.")
        require(old["run_id"] != new["run_id"], f"{name}: repetition must have its own run identifier.")
        pairs[name] = (original, repeated, old, new)
    return plan, cases, batches, pairs


def verify_opacity(study, plan, cases, batches, pairs):
    from comparison_bench.dataset import prompt_for_batch

    freeze = read_json(study / "freeze.json")
    input_path = study / "repetition-input.jsonl"
    input_digest = digest(input_path.read_bytes())
    question_run = study / "luna-question-only"
    question_config = read_json(question_run / "config.json")
    verify_condition(question_run, question_config, question_run.name, freeze)
    original_luna = pairs["luna"][2]
    for key in (*MATCHED_SETTINGS, "case_ids", "seed", "source_hashes", "expected_batches"):
        require(question_config[key] == original_luna[key],
                f"{question_run.name}: original {key} differs from the matched run.")

    phases = {
        name: {"named_original": (original, old), "named_repeat": (repeated, new)}
        for name, (original, repeated, old, new) in pairs.items()
    }
    phases["luna-question-only"] = {"named_original": (question_run, question_config)}
    settings = {}
    for name, runs in phases.items():
        original, named = runs["named_original"]
        opaque = study / f"opaque-{name}"
        config = read_json(opaque / "config.json")
        verify_condition(opaque, config, original.name, freeze)
        verify_subset_config(opaque, config, plan["case_ids"], input_path, input_digest, len(batches))
        require(config["prompt_protocol"] == f"{named['prompt_protocol']}-opaque-ids",
                f"{opaque.name}: expected the opaque-IDs protocol.")
        for key in ("timeout_seconds", "local_output_token_cap"):
            require(config[key] == named[key], f"{opaque.name}: {key} differs from the named run.")
        require(all(config["run_id"] != source["run_id"] for _, source in runs.values()),
                f"{opaque.name}: masking arm must have its own run identifier.")
        runs["opaque"] = (opaque, config)
        settings[name] = {
            phase: {key: run_config[key] for key in (
                "model", "backend", "view", "numeric_mode", "effort", "batch_size",
                "prompt_protocol", "timeout_seconds", "workers", "seed",
            )}
            for phase, (_, run_config) in runs.items()
        }

    digests = {}
    for view in ("full", "question-only"):
        prompts = [prompt_for_batch([cases[cid] for cid in batch], view, "direct") for batch in batches]
        digests[view] = {
            "named": [prompt_digest(prompt) for prompt in prompts],
            "opaque": [prompt_digest(opaque_prompt(prompt, batch)) for prompt, batch in zip(prompts, batches)],
        }
    require(digests["full"]["named"] == plan["prompt_hashes"], "Named opacity reference differs from plan.")
    return phases, settings, digests


@contextmanager
def completed_run(directory):
    """Hold a shared runner lock while reading outputs from a completed run."""
    summary = directory / "summary.json"
    if not summary.is_file():
        yield False
        return
    lock = directory / ".run-lock"
    if not lock.is_file():
        yield True
        return
    with lock.open("rb") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield summary.is_file()


def score_field(row, metric):
    score = row["score"]
    return score["strict_pass"] if metric == "strict" else score["checks"]["verdict"]


def load_selected(directory, config, indices, batches, hashes, cases, metric="strict"):
    rows = {}
    checked = 0
    for index, batch, expected in zip(indices, batches, hashes):
        file = directory / f"call-{index + 1:03d}.json"
        if not file.is_file():
            continue
        call = read_json(file)
        require(call["cases"] == batch and [row["id"] for row in call["rows"]] == batch,
                f"{file}: recorded case membership or order differs from the plan.")
        require(call["backend"] == config["backend"]
                and call["call_id"].startswith(f"{config['run_id']}-{index + 1:03d}"),
                f"{file}: batch is not from the configured run.")
        require(prompt_digest(call["prompt"]) == expected,
                f"{file}: recorded prompt differs from the matched plan.")
        for row in call["rows"]:
            case = cases[row["id"]]
            require(row["call_id"] == call["call_id"] and row["family"] == case["family"]
                    and row["score"]["gold_verdict"] == case["gold"]["verdict"],
                    f"{file}: recorded row metadata differs from the frozen case or batch.")
            require(type(score_field(row, metric)) is bool, f"{file}: {metric} outcome must be Boolean.")
            rows[row["id"]] = row
        checked += 1
    return rows, checked


def has_score(row):
    return row is not None and "execution_error" not in row


def failure_counts(selection, rows):
    attempted = [rows[case_id] for case_id in selection if case_id in rows]
    scored = [row for row in attempted if has_score(row)]
    return {
        "planned": len(selection),
        "attempted": len(attempted),
        "scored": len(scored),
        "unattempted": len(selection) - len(attempted),
        "execution_errors": len(attempted) - len(scored),
        "parse_errors": sum("parse_error" in row for row in scored),
        "tool_policy_violations": sum("model_violation" in row for row in scored),
        "format_failures": sum(not row["score"]["checks"]["format"] for row in scored),
    }


def pair_record(selection, original, repeated, metric="strict", left_name="original", right_name="repeat"):
    counts = Counter({"both_pass": 0, "original_only": 0, "repeat_only": 0, "neither": 0})
    excluded = Counter({"unattempted": 0, "execution_error": 0})
    for case_id in selection:
        left, right = original.get(case_id), repeated.get(case_id)
        if left is None or right is None:
            excluded["unattempted"] += 1
        elif not has_score(left) or not has_score(right):
            excluded["execution_error"] += 1
        else:
            index = 2 * score_field(left, metric) + score_field(right, metric)
            counts[("neither", "repeat_only", "original_only", "both_pass")[index]] += 1
    n = sum(counts.values())
    old_pass = counts["both_pass"] + counts["original_only"]
    new_pass = counts["both_pass"] + counts["repeat_only"]
    agreed = counts["both_pass"] + counts["neither"]
    return {
        "paired_scored": n,
        "paired_excluded": dict(excluded),
        f"paired_{metric}_outcomes": {
            "both_pass": counts["both_pass"],
            f"{left_name}_only": counts["original_only"],
            f"{right_name}_only": counts["repeat_only"],
            "neither": counts["neither"],
        },
        f"{left_name}_{metric}_passes": old_pass,
        f"{right_name}_{metric}_passes": new_pass,
        f"{right_name}_minus_{left_name}_percentage_points": 100 * (new_pass - old_pass) / n if n else None,
        f"{metric}_agreement_count": agreed,
        f"{metric}_agreement_rate": agreed / n if n else None,
        f"{left_name}_failures": failure_counts(selection, original),
        f"{right_name}_failures": failure_counts(selection, repeated),
    }


def ranking_record(selection, reports, phases=("original", "repeat")):
    if set(reports) != set(MODELS):
        return None
    common = [case_id for case_id in selection if all(
        has_score(rows.get(case_id)) for pair in reports.values() for rows in pair
    )]
    n = len(common)
    counts = {
        phase: {
            model: sum(rows[index][case_id]["score"]["strict_pass"] for case_id in common)
            for model, rows in reports.items()
        }
        for index, phase in enumerate(phases)
    }
    ranks = {
        phase: [
            sorted(name for name, val in by_model.items() if val == score)
            for score in sorted(set(by_model.values()), reverse=True)
        ] if n else []
        for phase, by_model in counts.items()
    }
    gaps = {}
    for left, right in (("sol", "luna"), ("terra", "luna"), ("sol", "terra")):
        phase_gaps = {phase: counts[phase][left] - counts[phase][right] for phase in phases}
        gaps[f"{left}_minus_{right}"] = {
            **{f"{phase}_percentage_points": 100 * gap / n if n else None
               for phase, gap in phase_gaps.items()},
            **{("gap_change_percentage_points" if len(phases) == 2
                else f"gap_change_{phase}_minus_{phases[0]}_percentage_points"):
                100 * (phase_gaps[phase] - phase_gaps[phases[0]]) / n if n else None
                for phase in phases[1:]},
        }
    return {
        "joint_scored": n,
        "joint_excluded": len(selection) - n,
        "strict_pass_counts": counts,
        "rank_groups": ranks,
        "ranking_agrees": all(ranks[phase] == ranks[phases[0]] for phase in phases) if n else None,
        "gaps": gaps,
    }


def opacity_record(selection, by_phase, metric):
    common = [case_id for case_id in selection if all(has_score(rows.get(case_id)) for rows in by_phase.values())]
    contrasts = [("named_original", "opaque")]
    if "named_repeat" in by_phase:
        contrasts.extend([("named_repeat", "opaque"), ("named_original", "named_repeat")])
    return {
        "metric": metric,
        "joint_scored": len(common),
        "joint_excluded": len(selection) - len(common),
        "phase_failures": {phase: failure_counts(selection, rows) for phase, rows in by_phase.items()},
        "paired": {
            f"{right}_vs_{left}": pair_record(common, by_phase[left], by_phase[right], metric, left, right)
            for left, right in contrasts
        },
    }


def opacity_report(study, plan, cases, batches, pairs, cohorts, verify_only):
    phases, settings, digests = verify_opacity(study, plan, cases, batches, pairs)
    reports = {}
    readiness = {}
    for name, roles in phases.items():
        with ExitStack() as stack:
            ready = {phase: stack.enter_context(completed_run(directory)) for phase, (directory, _) in roles.items()}
            status = {phase: {"complete": complete} for phase, complete in ready.items()}
            readiness[name] = status
            if verify_only or not all(ready.values()):
                continue
            reports[name] = {}
            for phase, (path, config) in roles.items():
                positions = plan["batch_positions_zero_indexed"] if phase == "named_original" else range(len(batches))
                view = config["view"]
                hashes = digests[view]["opaque" if phase == "opaque" else "named"]
                metric = "verdict" if view == "question-only" else "strict"
                rows, checked = load_selected(path, config, positions, batches, hashes, cases, metric)
                status[phase]["recorded_prompts_verified"] = checked
                reports[name][phase] = rows
    output = {"settings": settings, "expected_prompt_sha256": digests, "runs": readiness}
    if not verify_only:
        direct_phases = ("named_original", "named_repeat", "opaque")
        output["outcomes"] = {
            cohort: {
                "planned": len(selection),
                "comparisons": {
                    name: opacity_record(selection, rows, "verdict" if name == "luna-question-only" else "strict")
                    for name, rows in reports.items()
                },
                "ranking_on_nine_run_intersection": ranking_record(selection, {
                    name: tuple(reports[name][phase] for phase in direct_phases)
                    for name in MODELS if name in reports
                }, direct_phases),
            }
            for cohort, selection in cohorts.items()
        }
    return output


def report(study, include_all=False, verify_only=False, include_opacity=False):
    plan, cases, batches, pairs = verify_plan(study)
    output = {
        "plan_sha256": digest((study / "repetition-plan.json").read_bytes()),
        "freeze_sha256": digest((study / "freeze.json").read_bytes()),
        "configuration_verified": True,
        "planned_batch_positions_zero_indexed": plan["batch_positions_zero_indexed"],
        "planned_prompt_sha256": plan["prompt_hashes"],
        "cohort_composition": plan["cohort_composition"],
        "settings": {},
        "runs": {},
    }
    reports = {}
    for name, (original, repeated, old, new) in pairs.items():
        output["settings"][name] = {
            **{key: old[key] for key in ("model", "backend", "view", "numeric_mode", "effort", "batch_size",
                                         "prompt_protocol", "timeout_seconds", "local_output_token_cap")},
            "original_seed": old["seed"],
            "repeat_seed": new["seed"],
            "original_workers": old["workers"],
            "repeat_workers": new["workers"],
        }
        with ExitStack() as stack:
            old_ready = stack.enter_context(completed_run(original))
            new_ready = stack.enter_context(completed_run(repeated))
            run_status = {"original_complete": old_ready, "repeat_complete": new_ready}
            output["runs"][name] = run_status
            if verify_only or not (old_ready and new_ready):
                continue
            old_rows, old_checked = load_selected(original, old, plan["batch_positions_zero_indexed"],
                                                  batches, plan["prompt_hashes"], cases)
            new_rows, new_checked = load_selected(repeated, new, range(len(batches)),
                                                  batches, plan["prompt_hashes"], cases)
            run_status["original_recorded_prompts_verified"] = old_checked
            run_status["repeat_recorded_prompts_verified"] = new_checked
            reports[name] = old_rows, new_rows
    cohorts = {"authored": [case_id for case_id in plan["case_ids"] if not case_id.startswith("wdi-")]}
    if include_all:
        cohorts["all"] = plan["case_ids"]
    if not verify_only:
        output["outcomes"] = {
            cohort: {
                "planned": len(selection),
                "paired": {name: pair_record(selection, *pair) for name, pair in reports.items()},
                "ranking_on_six_run_intersection": ranking_record(selection, reports),
            }
            for cohort, selection in cohorts.items()
        }
    if include_opacity:
        output["opacity"] = opacity_report(study, plan, cases, batches, pairs, cohorts, verify_only)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="Directory containing the formal freeze and repetition plan.")
    parser.add_argument("--include-all", action="store_true", help="Include authored and WDI cases together as well.")
    parser.add_argument("--include-opacity", action="store_true", help="Include matched opaque case-ID conditions.")
    parser.add_argument("--verify-only", action="store_true", help="Verify the plan and configurations without reading results.")
    args = parser.parse_args(argv)
    try:
        result = report(args.study.resolve(), args.include_all, args.verify_only, args.include_opacity)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
