"""Replay the historical and target-visible verdict arms from their original replies."""

import argparse
from collections import Counter
import json
from pathlib import Path

import run_v3_target_cue as cue
from report_neutral_v3 import replay_packet
from report_v3_direct_coverage import Observation, answer_row, fail_if
from report_v3_direct_pairs import correct, has_response, valid_format
from report_v3_verdict_evidence import coverage


MISSING = Observation("unsubmitted")


def replay(path, prompt, cases, call_prefix, model):
    if not path.is_file():
        return {}
    packet = json.loads(path.read_bytes())
    fail_if(packet["prompt"] != prompt or packet["cases"] != [case["id"] for case in cases]
            or packet["backend"] != cue.SETTINGS["backend"]
            or not (packet["call_id"] == call_prefix or packet["call_id"].startswith(call_prefix + "-")),
            f"Incorrect case order, prompt or call ID at {path}.")
    metadata = packet.get("model_metadata", {})
    fail_if(not packet.get("execution_error") and
            (metadata.get("model"), metadata.get("effort")) != (model, cue.SETTINGS["effort"]),
            f"Incorrect model or reasoning setting at {path}.")
    rebuilt = replay_packet(packet, cases, "full", True)
    fail_if(rebuilt != packet["rows"], f"Retained case rows do not replay at {path}.")
    response = packet.get("response")
    returned = isinstance(response, str)
    return {row["id"]: answer_row(row, returned, returned and bool(response.strip())) for row in rebuilt}


def summarize(pairs):
    totals, transitions = Counter(), Counter()
    for _, original, variant in pairs:
        if not (has_response(original) and has_response(variant)):
            continue
        totals[correct(original, "verdict"), correct(variant, "verdict")] += 1
        left, right = (obs.grade["predicted_verdict"] if valid_format(obs) else "unscorable"
                       for obs in (original, variant))
        transitions[left, right] += 1
    matched = sum(totals.values())
    return {
        "case_pairs_planned": len(pairs), "joint_returns": matched,
        "historical_control": coverage([item[1] for item in pairs]),
        "target_visible": coverage([item[2] for item in pairs]),
        "joint_return_contingency": {"both": totals[True, True], "original_only": totals[True, False],
                                     "target_only": totals[False, True], "neither": totals[False, False]},
        "target_minus_original_on_joint_returns": (totals[False, True] - totals[True, False]) / matched if matched else None,
        "prediction_transitions": [{"original": a, "target_visible": b, "cases": n}
                                   for (a, b), n in sorted(transitions.items())],
    }


def report(directory, alias):
    manifest, chosen = cue.verify(directory)
    frozen_hash = cue.fingerprint(directory / "freeze.json")
    model = cue.MODELS[alias]
    run = directory / "variant" / alias
    config = json.loads((run / "config.json").read_bytes())
    expected = {**cue.SETTINGS, "model": model, "freeze_sha256": frozen_hash,
                "prompt_protocol": cue.PROTOCOL + "-numeric-target-cue", "planned_cases": manifest["cases"]}
    fail_if(any(config.get(k) != v for k, v in expected.items()), "The target-visible run does not match its freeze.")
    pairs, batches = [], []
    for record in manifest["batches"]:
        cohort, source = record["source_cohort"], record["source_batch_id"]
        group = chosen[cohort, source]
        cfg_path = manifest["source_cohorts"][cohort]["control_configs"][alias]["path"]
        control_config = cue.PROJECT / cfg_path
        old = json.loads(control_config.read_bytes())
        batch_id = record["batch_id"]
        archives = [control_config.parent / f"call-{source}.json", run / f"call-{batch_id}.json"]
        prompts = [(directory / record["prompts"][arm]["path"]).read_text(encoding="utf-8")
                   for arm in ("control", "numeric-target")]
        prefixes = [f"{old['run_id']}-{source}", f"{config['run_id']}-{batch_id}"]
        original, variant = [replay(path, prompt, group, call_id, model)
                             for path, prompt, call_id in zip(archives, prompts, prefixes)]
        pairs.extend((case, original.get(case["id"], MISSING), variant.get(case["id"], MISSING)) for case in group)
        batches.append({"batch": batch_id, "source_cohort": cohort, "source_batch": source,
                        "archive_sha256": [cue.fingerprint(p) if p.is_file() else None for p in archives]})
    return {
        "freeze_sha256": frozen_hash, "model": model, "batches": batches,
        "comparison": summarize(pairs),
        "by_gold_label": {label: summarize([item for item in pairs if item[0]["gold"]["verdict"] == label])
                          for label in cue.VERDICTS},
        "design": manifest["analysis"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=cue.STUDY)
    parser.add_argument("--model", choices=cue.MODELS, default="sol62")
    args = parser.parse_args()
    try:
        result = report(args.directory.resolve(), args.model)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
