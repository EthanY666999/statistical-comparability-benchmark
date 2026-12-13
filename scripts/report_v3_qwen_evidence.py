"""Verify, plan, and replay the fixed Qwen V3 mixed-evidence diagnostic offline."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shlex
import sys

sys.dont_write_bytecode = True

from publish_v3_claude_evidence import CONDITIONS, EXCHANGE, FREEZE_SHA256, FREEZE_VERSION, PROJECT, STUDY, render
from import_claude_delivery import checked_member, decode_json, digest, make_study_context, member, require
from report_ai_galaxy import BUDGET_LIMIT, archive_batch, cost_record
from v3_evidence_pairs import read_frozen, read_jsonl, score_pairs, verify_pair
from comparison_bench.dataset import load_cases


MODEL = "qwen3.8-flash"
MAX_TOKENS = 16384
ROOT = PROJECT / "runs/comparison-v3-qwen-evidence-mixed-v2" / MODEL
IDS = ("001", "002", "003", "004")
CONTRASTS = {"invalid-to-insufficient": 12, "label-preserving": 12}


def pair_sources(freeze):
    challenge = PROJECT / "runs/comparison-v3-challenge"
    source = decode_json(checked_member(challenge, "freeze.json", freeze["source_freeze_sha256"]))
    for relative, expected in source["files"].items():
        checked_member(PROJECT, relative, expected)
    originals = {case["id"]: case for case in load_cases([PROJECT / path for path in source["files"]])}
    pairs = {}
    for relative, expected in freeze["pair_specification_sha256"].items():
        checked_member(PROJECT, relative, expected)
        for pair in read_jsonl(PROJECT / relative):
            require(pair["pair_id"] not in pairs, f"Repeated source pair: {pair['pair_id']}.")
            pairs[pair["pair_id"]] = pair
    return originals, pairs


def validate_pairs(freeze, arms):
    originals, pairs = pair_sources(freeze)
    rows = freeze["pair_provenance"]
    counts = Counter(row["contrast"] for row in rows)
    require(counts == CONTRASTS and len({row["pair_id"] for row in rows}) == 24
            and len({row["case_id"] for row in rows}) == 24, "The frozen contrast inventory differs.")
    arm_balance, sham_labels, measurements_changed = Counter(), Counter(), Counter()
    for position, row in enumerate(rows):
        pair = pairs[row["pair_id"]]
        verify_pair(pair, originals, mixed=True)
        side = row["decisive_arm"]
        require(side in arms and row["contrast"] == pair["contrast"] and row["changed"] == pair["changed_evidence_ids"],
                "The frozen provenance differs from the reviewed source pair.")
        alternative = "b" if side == "a" else "a"
        d, b = arms[side][position], arms[alternative][position]
        require(d == pair["with_decisive_evidence"] and b == pair["without_decisive_evidence"]
                and d["id"] == row["case_id"], "The frozen ingress arms differ from the reviewed pair.")
        arm_balance[row["contrast"], side] += 1
        measurements_changed[row["contrast"]] += d["measurements"] != b["measurements"]
        if row["contrast"] == "label-preserving":
            sham_labels[d["gold"]["verdict"]] += 1
    require(all(arm_balance[contrast, side] == 6 for contrast in CONTRASTS for side in arms),
            "The arm randomization is no longer balanced within each contrast.")
    return {"pairs": counts, "decisive_side_by_contrast": {
                contrast: {side: arm_balance[contrast, side] for side in arms} for contrast in CONTRASTS},
            "sham_gold_labels": sham_labels, "pairs_with_linked_measurement_changes": measurements_changed,
            "case_question_and_numeric_target_unchanged": True,
            "aligned_evidence_ids_and_single_reviewed_excerpt_change": True,
            "source_pair_files_sha256": freeze["pair_specification_sha256"]}


def verified_inputs(exchange):
    freeze_bytes = checked_member(STUDY, "freeze.json", FREEZE_SHA256)
    freeze = read_frozen(STUDY)
    runtime_bytes = member(STUDY, "runtime-protocol.json")
    require(freeze["version"] == FREEZE_VERSION and (freeze["pair_count"], freeze["batch_size"], freeze["runner_seed"]) ==
            (24, 6, None) and freeze["no_shared_product_in_batch"], "The source intervention freeze differs.")
    arms = {a: load_cases([STUDY / f"arm-{a}.jsonl"]) for a in ("a", "b")}
    proof = validate_pairs(freeze, arms)
    archived = {}
    for name, (arm, view) in CONDITIONS.items():
        version = f"{FREEZE_VERSION}-{name}-24-opaque-direct"
        study = STUDY / "claude-studies" / name
        config, batches, manifest_sha, _, _, parser, score, _ = make_study_context(study, exchange, version)
        prefix = f"spec/{version}"
        manifest = decode_json(checked_member(exchange, f"{prefix}/manifest.json", manifest_sha))
        overlay = decode_json(checked_member(study, "freeze.json", manifest["official_freeze_hash"]))
        require(overlay["source_freeze_sha256"] == digest(freeze_bytes)
                and overlay["source_runtime_protocol_sha256"] == digest(runtime_bytes)
                and overlay["view"] == view and overlay["verdict_only"] is True
                and manifest["evaluation_target"] == "verdict-only" and list(batches) == list(IDS),
                f"{name}: ingress differs from the reviewed verdict-only experiment.")
        expected_q = [f"q{i:02d}" for i in range(1, 7)]
        for i, batch in enumerate(batches.values()):
            chunk = arms[arm][6*i:6*(i+1)]
            require(batch["cases"] == chunk and batch["visible"] == expected_q
                    and len({case["family"] for case in chunk}) == 6
                    and digest(batch["prompt"]) == freeze["prompt_sha256"][arm][view][i],
                    f"{name}: archive needs the same six product-disjoint inputs and opaque positions.")
        archived[name] = {"version": version, "view": view, "manifest": manifest, "manifest_sha256": manifest_sha,
                          "batches": batches, "parse": parser, "score": score, "config": config}
    qarm = archived["question-only"]
    question_b, _, _ = render(arms["b"], "question-only", 6)
    for batch_id in IDS:
        q = qarm["batches"][batch_id]["prompt"]
        require(q == question_b[f"batches/{batch_id}.prompt.txt"], "The question arm could identify a display arm.")
        header, bare = q.decode().rsplit("\n\n", 1)
        bare = json.loads(bare)
        for arm in ("full-a", "full-b"):
            full_header, payload = archived[arm]["batches"][batch_id]["prompt"].decode().rsplit("\n\n", 1)
            full = json.loads(payload)
            require(header == full_header and list(full) == list(bare)
                    and all(set(bare[key]) == {"proposed_analysis"}
                            and {k: v for k, v in full[key].items() if k not in {"source_excerpts", "measurements"}}
                            == bare[key] for key in full),
                    f"{arm}/{batch_id}: the verdict schema or proposal changed across evidence conditions.")

    proof.update(source_freeze_sha256=FREEZE_SHA256, ingress={name: {
        "spec_version": entry["version"], "view": entry["view"], "manifest_sha256": entry["manifest_sha256"],
        "prompt_sha256": {batch_id: digest(entry["batches"][batch_id]["prompt"]) for batch_id in IDS},
        "private_case_mapping_sha256": digest(member(STUDY / "claude-studies" / name,
                                             f"exchange-mappings/{entry['version']}.json")),
    } for name, entry in archived.items()}, byte_identical_question_only_projection=True,
                 verdict_only_schema_and_opaque_ids_fixed=True, calls_maximum=12)
    return freeze, arms, archived, proof


def command(exchange, output, archived, stream):
    args = ["python3", "-B", "scripts/run_ai_galaxy.py", "--spec"]
    args.extend(str(exchange / "spec" / entry["version"]) for entry in archived.values())
    args.extend(("--output", str(output), "--model", MODEL, "--batches", *IDS, "--max-tokens", str(MAX_TOKENS)))
    if stream:
        args.append("--stream")
    return {"argv": args, "shell": shlex.join(args)}


def observations(output, arm, stream):
    folder = output / arm["version"]
    require(not folder.is_dir() or all(p.is_dir() and p.name in IDS for p in folder.iterdir()),
            f"Unexpected outputs or extra batches in {folder}.")
    results, archived = {}, []
    for batch_id, batch in arm["batches"].items():
        parts = batch["cases"], batch["visible"], batch["prompt"]
        record, answer = archive_batch(output, folder, MODEL, batch_id, parts, arm["manifest"],
                                       arm["manifest_sha256"], arm["parse"], MAX_TOKENS, stream)
        if record["state"] in {"unsubmitted", "pending"}:
            archived.append(record)
            continue
        error = None
        if record["state"] in {"transport_failure", "provider_failure"}:
            error = record["state"]
        elif record["returned_model"] != MODEL:
            error = "unverified_returned_model"
        elif record["response_encoding"] != ("sse" if stream else "json"):
            error = "inconsistent_response_framing"
        if error is not None:
            record["scoring_exclusion"] = error
        archived.append(record)
        for visible, case in zip(batch["visible"], batch["cases"]):
            fields = answer[visible] if answer is not None and error is None else None
            row = {"id": case["id"], "score": arm["score"](case, fields, "question-only")}
            if error:
                row["execution_error"] = error
            elif record["state"] != "evaluated":
                row["parse_error"] = record["state"]
            results[case["id"]] = row
    return results, archived


def replay(freeze, arms, specifications, output, stream):
    rows, audits, attempts = {}, {}, []
    for name, arm in specifications.items():
        rows[name], archived = observations(output, arm, stream)
        audits[name] = {"batches": archived, "states": Counter(record["state"] for record in archived),
                        "exclusions": Counter(record["scoring_exclusion"] for record in archived if "scoring_exclusion" in record),
                        "cost_and_usage": cost_record(MODEL, archived)}
        attempts.extend(archived)
    by_id_a, by_id_b = ({case["id"]: case for case in arms[key]} for key in ("a", "b"))
    reports = {}
    for kind, planned in CONTRASTS.items():
        provenance = [row for row in freeze["pair_provenance"] if row["contrast"] == kind]
        grades = score_pairs(provenance, rows["full-a"], rows["full-b"], rows["question-only"], by_id_a, by_id_b)
        endpoint = {"correct_directional_flips": grades["full_both_correct"]} if kind == "invalid-to-insufficient" else {
            "same_label_predictions": grades["same_prediction_both_arms"],
            "both_correct_same_label": grades["full_both_correct"],
        }
        reports[kind] = {"planned": planned, "status": "complete" if grades["common_triplets"] == planned else "partial",
                         "primary_endpoints": endpoint, **grades}
    return {"arms": audits, "budget_cny": str(BUDGET_LIMIT), "all_attempt_cost_and_usage": cost_record(MODEL, attempts),
            "contrasts": reports}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     epilog="The command action prints one bounded launch plan. It never makes a request.")
    parser.add_argument("action", choices=("verify", "commands", "replay"))
    parser.add_argument("--exchange", type=Path, default=EXCHANGE)
    parser.add_argument("--run", type=Path, default=ROOT,
                        help="Isolated Qwen output root; must contain only the three planned version directories.")
    parser.add_argument("--framing", choices=("sse", "nonstream"), default="sse")
    args = parser.parse_args(argv)
    try:
        exchange, output = args.exchange.resolve(), args.run.resolve()
        stream = args.framing == "sse"
        freeze, arms, specifications, proof = verified_inputs(exchange)
        result = {
            "model": MODEL, "requested_max_output_tokens": MAX_TOKENS, "requested_reasoning": "gateway_default",
            "framing": args.framing, "input_proof": proof, "run": str(output),
            "scope": "Isolated 24-pair verdict-only mechanism diagnostic, with four batches per arm and no retries.",
        }
        require(not output.exists() or (output.is_dir() and all(
            p.is_dir() and p.name in {item["version"] for item in specifications.values()} for p in output.iterdir())),
            "Unexpected files or models in the isolated output root.")
        if args.action == "commands":
            require(not output.exists() or not any(output.rglob("request.json")),
                    "This fixed command is available only before submission. Replay the existing logs.")
            result["launch"] = command(exchange, output, specifications, stream)
        elif args.action == "replay":
            result["analysis"] = replay(freeze, arms, specifications, output, stream)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
