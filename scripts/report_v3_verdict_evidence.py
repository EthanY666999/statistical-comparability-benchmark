"""Verify and summarize the six-cohort matched verdict-only evidence ablation."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from comparison_bench.dataset import prompt_for_batch
from comparison_bench.study import _interval
from report_neutral_v3 import MODES, read_idle_run, replay_packet, verify_configuration, verify_records
from report_v3_direct_coverage import COHORTS, PROJECT, Observation, answer_row, cohort_context, fail_if
from report_v3_direct_pairs import correct, has_response, paired_metric, valid_format


MODELS = {"luna": "gpt-6-luna", "sol62": "gpt-6.2-sol"}
ARMS = {"full": "verdict-full", "question_only": "verdict-question-only"}
LABELS = ("valid", "invalid", "insufficient")
MISSING = Observation("unsubmitted")
DEFAULT_OUTPUT = PROJECT / "runs/comparison-v3-preparation/verdict-evidence-pooled.json"


def digest(data):
    return sha256(data).hexdigest()


def prompt_hashes(cohort):
    if cohort.name != "neutral":
        return cohort.freeze["prompt_sha256"], None
    raw = (cohort.directory / "matched-verdict-freeze.json").read_bytes()
    side = json.loads(raw)
    fail_if(side["base_freeze_sha256"] != cohort.freeze_hash
            or side["protocol"] != "measurements-v4-opaque-ids-matched-verdict-v3",
            "The neutral matched-verdict freeze differs from the verified base cohort or protocol.")
    return {f"verdict-{key}": values for key, values in side["prompt_sha256"].items()}, digest(raw)


def ablation_prompts(cohort, hashes):
    variants = {}
    for mode in ARMS.values():
        fail_if(len(hashes[mode]) != len(cohort.batches), f"{cohort.name}/{mode}: incomplete prompt freeze.")
        view, verdict_only, checklist = MODES[mode]
        variants[mode] = {}
        for i, (batch_id, batch) in enumerate(cohort.batches.items()):
            rendered = prompt_for_batch(batch["cases"], view, "direct", opaque_case_ids=True,
                                        verdict_only=verdict_only, audit_checklist=checklist)
            fail_if(digest(rendered.encode("utf-8")) != hashes[mode][i],
                    f"{cohort.name}/{mode}/{batch_id}: the reconstructed prompt hash differs.")
            variants[mode][batch_id] = rendered
    for batch_id, batch in cohort.batches.items():
        full_header, full_json = variants[ARMS["full"]][batch_id].rsplit("\n\n", 1)
        q_header, q_json = variants[ARMS["question_only"]][batch_id].rsplit("\n\n", 1)
        full, question_only = json.loads(full_json), json.loads(q_json)
        fail_if(full_header != q_header or list(full) != list(question_only) or list(full) != batch["visible"],
                f"{cohort.name}/{batch_id}: task instructions, schema or visible positions differ.")
        for key, case in full.items():
            bare = {field: value for field, value in case.items() if field not in {"source_excerpts", "measurements"}}
            fail_if(set(bare) != {"proposed_analysis"} or bare != question_only[key]
                    or "source_excerpts" not in case,
                    f"{cohort.name}/{batch_id}/{key}: non-evidence content differs or evidence is absent.")
    return variants


def verified_arm(cohort, alias, mode, expected, hashes):
    model = MODELS[alias]
    path = cohort.directory / f"{alias}-{mode}"
    config_path = path / "config.json"
    if not config_path.is_file():
        fail_if(any(path.glob("call-*.json")), f"{path}: retained calls have no registered configuration.")
        return {}, {"status": "unsubmitted", "verified_batch_sha256": {}}
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes)
    verify_configuration(config, cohort.config["source_hashes"], cohort.cases, model,
                         cohort.config["seed"], mode, cohort.config["effort"], cohort.config["batch_size"])
    for key in ("expected_batches", "timeout_seconds", "local_output_token_cap"):
        fail_if(config.get(key) != cohort.config[key], f"{path}: {key} differs from the frozen joint settings.")
    run_id = config.get("run_id")
    fail_if(not isinstance(run_id, str) or not run_id, f"{path}: no valid run identifier.")
    view, verdict_only, _ = MODES[mode]
    rows, replayable, batch_digests = {}, {}, {}
    batches_with_envelope_errors = 0
    with read_idle_run(path) as idle:
        for file in sorted(path.glob("call-*.json")):
            batch_id = file.stem.removeprefix("call-")
            fail_if(batch_id not in expected, f"{file}: outside the verified arm.")
            raw = file.read_bytes()
            packet = json.loads(raw)
            batch = cohort.batches[batch_id]
            prefix = f"{run_id}-{batch_id}"
            fail_if(packet["prompt"] != expected[batch_id] or packet["cases"] != batch["ids"]
                    or packet.get("backend") != "codex"
                    or not (packet["call_id"] == prefix or packet["call_id"].startswith(prefix + "-")),
                    f"{file}: archived request differs from the verified arm.")
            metadata = packet.get("model_metadata", {})
            fail_if(not packet.get("execution_error")
                    and (metadata.get("model"), metadata.get("effort")) != (model, cohort.config["effort"]),
                    f"{file}: archived model or effort differs.")
            rebuilt = replay_packet(packet, batch["cases"], view, verdict_only)
            fail_if(rebuilt != packet["rows"], f"{file}: replay does not match retained case rows.")
            returned = isinstance(packet.get("response"), str)
            for row in rebuilt:
                fail_if(row["id"] in rows, f"{file}: repeated case ID.")
                rows[row["id"]] = answer_row(row, returned)
                replayable[row["id"]] = row
            batch_digests[batch_id] = digest(raw)
            batches_with_envelope_errors += int("batch_envelope_error" in packet)
        if idle:
            verified = verify_records(path, cohort.cases, replayable, mode, cohort.config["batch_size"],
                                      hashes, model=model, effort=cohort.config["effort"])
            fail_if(verified != len(batch_digests), f"{path}: archived batch inventory changed during verification.")
    full = sum(has_response(row) for row in rows.values()) == len(cohort.cases)
    return rows, {"status": "complete_verdict_returns" if full else "partial" if rows else "unsubmitted",
                  "writer_active": not idle, "configuration_sha256": digest(config_bytes),
                  "verified_batch_sha256": batch_digests,
                  "archived_batches_with_envelope_errors": batches_with_envelope_errors}


def coverage(observations):
    states = Counter(observation.state for observation in observations)
    n = len(observations)
    returned = sum(has_response(item) for item in observations)
    parsed = sum(has_response(item) and item.grade is not None for item in observations)
    shaped = sum(valid_format(item) for item in observations)
    strict = sum(correct(item, "verdict") for item in observations)
    return {"planned": n, "attempted": n - states["unsubmitted"], "unsubmitted": states["unsubmitted"],
            "returned": returned, "parsed": parsed, "valid_format": shaped,
            "transport_failures": states["transport_failure"], "tool_policy_violations": states["tool_policy_violation"],
            "parse_failures": states["parse_failure"], "omitted_cases": states["omitted_case"],
            "format_failures_after_parse": parsed - shaped, "strict_verdict_correct": strict,
            "strict_verdict_rate_on_returns": strict / returned if returned else None,
            "strict_verdict_rate_planned_missing_as_failure": strict / n if n else None,
            "states": dict(sorted(states.items()))}


def contrast(items, batch_ids, reps, seed):
    observed = defaultdict(list)
    for cohort, case, full, question in items:
        if has_response(full) and has_response(question):
            key = cohort, batch_ids[case["id"]]
            observed[key].append(int(correct(full, "verdict")) - int(correct(question, "verdict")))
    matched = sum(map(len, observed.values()))
    n = len(items)
    result = {
        "status": "complete_returned_pairs" if matched == n and n else
        "partial_joint_returns_descriptive_only" if matched else "no_joint_returns",
        "planned": n,
        "joint_returned": matched,
        "joint_valid_format": sum(valid_format(full) and valid_format(q) for _, _, full, q in items),
        "only_full_returned": sum(has_response(full) and not has_response(q) for _, _, full, q in items),
        "only_question_returned": sum(has_response(q) and not has_response(full) for _, _, full, q in items),
        "neither_returned": sum(not has_response(full) and not has_response(q) for _, _, full, q in items),
        "full": coverage([item[2] for item in items]),
        "question_only": coverage([item[3] for item in items]),
        "paired_strict_verdict": paired_metric(items, "verdict", reps, seed),
        "batch_clusters_matched": len(observed),
        "prompt_batch_cluster_95_interval_conditional_on_joint_returns": _interval(observed, reps, seed),
    }
    return result


def report(exchange, reps=5000, seed=113):
    groups = [cohort_context(label, exchange) for label in COHORTS]
    planned = {cohort.name: len(cohort.cases) for cohort in groups}
    fail_if(sum(planned.values()) != 400 or sum(n for key, n in planned.items() if key != "neutral") != 310
            or len({case["id"] for cohort in groups for case in cohort.cases}) != 400,
            "Expected six cohorts with 400 distinct cases, including 310 prospective cases.")
    by_model, provenance = defaultdict(dict), {}
    batch_ids = {}
    for cohort in groups:
        frozen, secondary_hash = prompt_hashes(cohort)
        expected = ablation_prompts(cohort, frozen)
        cohort_meta = {"planned": planned[cohort.name], "freeze_sha256": cohort.freeze_hash,
                       "matched_verdict_freeze_sha256": secondary_hash,
                       "verified_prompt_pairs": len(expected[ARMS["full"]]), "models": {}}
        provenance[cohort.name] = cohort_meta
        for batch_id, batch in cohort.batches.items():
            batch_ids.update((case["id"], batch_id) for case in batch["cases"])
        for alias in MODELS:
            full, full_meta = verified_arm(cohort, alias, ARMS["full"], expected[ARMS["full"]], frozen[ARMS["full"]])
            question, q_meta = verified_arm(cohort, alias, ARMS["question_only"],
                                            expected[ARMS["question_only"]], frozen[ARMS["question_only"]])
            cohort_meta["models"][alias] = {"full": full_meta, "question_only": q_meta}
            by_model[alias][cohort.name] = [
                (cohort.name, case, full.get(case["id"], MISSING), question.get(case["id"], MISSING))
                for case in cohort.cases
            ]
    comparisons = {}
    for alias, cohorts in by_model.items():
        scopes = {
            "pooled_400": [item for items in cohorts.values() for item in items],
            "prospective_310": [item for name, items in cohorts.items() if name != "neutral" for item in items],
            **cohorts,
        }
        comparisons[alias] = {
            "model": MODELS[alias],
            "scopes": {name: {**contrast(items, batch_ids, reps, seed),
                             "by_gold_class": {label: contrast(
                                 [item for item in items if item[1]["gold"]["verdict"] == label], batch_ids, reps, seed)
                                                   for label in LABELS}}
                       for name, items in scopes.items()},
        }
    return {
        "snapshot_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "design": {
            "estimand": "Full evidence minus question only on the same verified verdict-only task.",
            "prompt_checks": "Same instructions, verdict-only schema, proposal text, order and visible positions. "
                             "Only supporting excerpts and measurements are withheld. Neither arm specifies a numeric target.",
            "failure_handling": "Returned omissions, malformed answers and tool-policy failures count as incorrect. "
                                "Unreturned transport failures and absent calls do not enter joint-return estimates.",
            "planned_sensitivity": "The planned view assigns missing as failure. Bounds allow all missing outcomes to vary.",
            "intervals": "Separate paired 95% percentile resampling by source product and by prompt batch on joint returns. "
                         "Partial coverage intervals describe available matched cases only.",
            "replicates": reps, "seed": seed,
        },
        "cohorts": provenance, "comparisons": comparisons,
    }


def save_report(path, document):
    # Readers see either the previous complete analysis snapshot or the new one.
    data = json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        staging = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            staging.replace(path)
        finally:
            if staging.exists():
                staging.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exchange", type=Path, default=PROJECT.with_name(PROJECT.name + "-claude-exchange"))
    parser.add_argument("--report", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--replicates", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=113)
    args = parser.parse_args(argv)
    try:
        fail_if(args.replicates < 100, "Use at least 100 resamples for each cluster interval.")
        output = report(args.exchange.resolve(), reps=args.replicates, seed=args.seed)
        save_report(args.report.resolve(), output)
        print(args.report)
    except (OSError, TypeError, KeyError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
