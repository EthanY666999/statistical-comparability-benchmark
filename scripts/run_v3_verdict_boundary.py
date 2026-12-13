"""Prepare, run, or replay the fixed Wave 3 verdict-boundary sensitivity."""

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import shutil
from subprocess import SubprocessError
import sys
from tempfile import mkdtemp
from time import perf_counter

sys.dont_write_bytecode = True

from import_claude_delivery import checked_member, digest, member, require
from report_neutral_v3 import replay_packet
from report_v3_direct_coverage import PROJECT, answer_row, cohort_context, gpt_coverage
from report_v3_direct_pairs import correct, has_response, insufficient_diagnostic
from comparison_bench import budget
from comparison_bench.models import run_subscription
from comparison_bench.transport import parse_answer


BATCH_IDS = ("001", "005", "009", "013")
MODELS = {"sol61": "gpt-6.1-sol", "sol62": "gpt-6.2-sol"}
EFFORT = "low"
RUBRIC = (
    "When the supplied material leaves the target unresolved and does not establish that a specific step "
    "of the proposal is incompatible, use insufficient. Use invalid when the evidence establishes that a "
    "specified statistical operation or interpretation is incompatible. A null numerical result can "
    "accompany either invalid or insufficient."
)
SCHEMA = "Each case answer has the following fields."
BRANCH = "wave3-verdict-boundary-v1"
OUTPUT = PROJECT / "runs" / "comparison-v3-verdict-boundary"
EXCHANGE = PROJECT.with_name(PROJECT.name + "-claude-exchange")


def encode(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def write_fixed(path, content):
    with path.open("xb") as stream:
        stream.write(content)


def write_complete(path, content):
    stage = path.with_suffix(".pending")
    write_fixed(stage, content)
    stage.rename(path)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def revised_prompt(original):
    anchor = ("\n\n" + SCHEMA).encode("utf-8")
    insertion = (RUBRIC + "\n\n").encode("utf-8")
    require(original.count(anchor) == 1 and insertion not in original,
            "The original joint prompt has an unexpected answer-schema boundary.")
    offset = original.index(anchor) + 2
    revised = original[:offset] + insertion + original[offset:]
    require(revised[:offset] + revised[offset + len(insertion):] == original,
            "The revision changed other model-visible prompt bytes.")
    return revised, offset


def design(exchange):
    cohort = cohort_context("scale-wave3", exchange)
    require(cohort.config["effort"] == EFFORT and cohort.config["batch_size"] == 6
            and cohort.config["numeric_mode"] == "direct" and cohort.config["view"] == "full",
            "Wave 3 no longer matches the planned low-effort joint-direct condition.")
    checked_conditions = {alias: gpt_coverage(cohort, alias, model) for alias, model in MODELS.items()}
    batches = []
    prompts = {}
    baselines = {}
    for batch_id in BATCH_IDS:
        original = cohort.batches[batch_id]
        require(original["visible"] == [f"q{slot:02d}" for slot in range(1, 7)],
                f"Batch {batch_id} has a nonmatching key layout.")
        prompt, offset = revised_prompt(original["prompt"])
        prompt_path = f"batches/{batch_id}.prompt.txt"
        prompts[prompt_path] = prompt
        attached = {}
        for alias, condition in checked_conditions.items():
            path = f"{alias}-joint-full/call-{batch_id}.json"
            require(batch_id in condition.batches, f"Original batch {batch_id} is unavailable for {alias}.")
            raw = member(cohort.directory, path)
            record = json.loads(raw)
            require(record["prompt"].encode("utf-8") == original["prompt"]
                    and record["cases"] == original["ids"]
                    and record["rows"] == replay_packet(record, original["cases"], "full", False)
                    and isinstance(record.get("response"), str) and not record.get("execution_error")
                    and record.get("model_metadata", {}).get("model") == MODELS[alias]
                    and record["model_metadata"].get("effort") == EFFORT,
                    f"Original batch {batch_id} does not replay or has no response for {alias}.")
            attached[alias] = {"path": path, "sha256": digest(raw),
                               "response_sha256": digest(record["response"].encode("utf-8")),
                               "call_id": record["call_id"]}
            baselines[alias, batch_id] = record
        batches.append({
            "batch_id": batch_id, "case_ids": original["ids"], "visible_case_ids": original["visible"],
            "original_prompt_sha256": digest(original["prompt"]),
            "unchanged_evidence_packet_sha256": digest(original["prompt"].rpartition(b"\n\n")[2]),
            "revised_prompt_path": prompt_path, "revised_prompt_sha256": digest(prompt),
            "insertion_byte_offset": offset, "original_calls": attached,
        })
    freeze = {
        "version": BRANCH, "base_spec_version": cohort.version, "base_freeze_sha256": cohort.freeze_hash,
        "base_manifest_sha256": cohort.manifest_hash, "source_hashes": cohort.config["source_hashes"],
        "source_runner_sha256": cohort.freeze["runner_sha256"],
        "branch_code_sha256": digest(Path(__file__).read_bytes()),
        "scorer_code_sha256": digest((PROJECT / "scripts/report_neutral_v3.py").read_bytes()),
        "view": "full", "numeric_mode": "direct", "effort": EFFORT,
        "timeout_seconds": cohort.config["timeout_seconds"], "models": MODELS,
        "selection": "Fixed Wave 3 batch positions 001, 005, 009 and 013 with all six original slot occupants.",
        "planned_calls": len(MODELS) * len(BATCH_IDS), "planned_cases_per_model": len(BATCH_IDS) * 6,
        "automatic_retries": 0, "rubric_insertion": RUBRIC, "batches": batches,
    }
    return freeze, prompts, cohort, baselines


def prepare(directory, freeze, prompts):
    if directory.exists():
        verify_freeze(directory, freeze, prompts)
        return
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=".verdict-boundary-", dir=directory.parent))
    try:
        (staging / "batches").mkdir()
        for path, prompt in prompts.items():
            write_fixed(staging / path, prompt)
        write_fixed(staging / "freeze.json", encode(freeze))
        staging.rename(directory)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def verify_freeze(directory, freeze, prompts):
    plan = member(directory, "freeze.json")
    require(plan == encode(freeze), "The retained sensitivity freeze differs from the verified design.")
    for path, prompt in prompts.items():
        file = checked_member(directory, path, digest(prompt))
        require(file == prompt, f"The retained sensitivity prompt changed: {path}.")
    return digest(plan)


def call_identity(freeze_sha, alias, batch_id):
    return f"{BRANCH}-{freeze_sha[:16]}-{alias}-{batch_id}"


def packet_header(freeze_sha, alias, batch, prompt):
    return {
        "call_id": call_identity(freeze_sha, alias, batch["batch_id"]),
        "backend": "codex", "requested_model": MODELS[alias], "requested_effort": EFFORT,
        "branch_freeze_sha256": freeze_sha, "batch_id": batch["batch_id"],
        "cases": batch["case_ids"], "prompt": prompt.decode("utf-8"),
        "prompt_sha256": batch["revised_prompt_sha256"],
        "baseline_call_sha256": batch["original_calls"][alias]["sha256"],
    }


def response_envelope(packet, visible):
    if packet.get("execution_error") or packet.get("model_metadata", {}).get("tool_types"):
        return None
    try:
        response = parse_answer(packet["response"])
    except ValueError:
        return None
    if not isinstance(response, dict):
        return None
    expected, found = set(visible), set(response)
    if expected == found:
        return None
    return {"missing_visible_case_ids": sorted(expected - found),
            "unexpected_visible_case_ids": sorted(found - expected)}


def verified_call(directory, freeze_sha, alias, batch, context, prompt):
    batch_id = batch["batch_id"]
    folder = directory / alias
    call_path = folder / f"call-{batch_id}.json"
    marker_path = folder / f"attempt-{batch_id}.json"
    if not call_path.is_file() and not marker_path.is_file():
        return "unsubmitted", None
    header = packet_header(freeze_sha, alias, batch, prompt)
    marker = json.loads(member(folder, marker_path.name))
    seal = {key: header[key] for key in ("call_id", "branch_freeze_sha256", "prompt_sha256")}
    require(all(marker.get(key) == value for key, value in seal.items()),
            f"Attempt marker differs for {alias}/{batch_id}.")
    if not call_path.is_file():
        return "submitted_without_terminal_archive", None
    packet = json.loads(member(folder, call_path.name))
    require(all(packet.get(key) == value for key, value in header.items()),
            f"Archived prompt or run metadata differs for {alias}/{batch_id}.")
    require(packet["rows"] == replay_packet(packet, context["cases"], "full", False)
            and packet.get("batch_envelope_error") == response_envelope(packet, context["visible"]),
            f"Archived response does not replay for {alias}/{batch_id}.")
    if packet.get("execution_error"):
        require("response" not in packet, f"Transport failure has unexpected reply: {alias}/{batch_id}.")
        return "transport_failure", packet
    raw = checked_member(folder, f"response-{batch_id}.txt", packet["response_sha256"])
    require(raw == packet["response"].encode("utf-8")
            and packet["model_metadata"].get("model") == MODELS[alias]
            and packet["model_metadata"].get("effort") == EFFORT
            and isinstance(packet["model_metadata"].get("usage"), dict),
            f"Raw reply, usage or model metadata differs for {alias}/{batch_id}.")
    return "returned", packet


@contextmanager
def run_lock(directory):
    with (directory / ".run-lock").open("ab") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def launch(directory, freeze, freeze_sha, prompts, cohort, pro_cap):
    with run_lock(directory):
        for alias, model in MODELS.items():
            folder = directory / alias
            folder.mkdir(exist_ok=True)
            for batch in freeze["batches"]:
                batch_id = batch["batch_id"]
                context = cohort.batches[batch_id]
                prompt = prompts[batch["revised_prompt_path"]]
                state, _ = verified_call(directory, freeze_sha, alias, batch, context, prompt)
                if state != "unsubmitted":
                    continue
                packet = packet_header(freeze_sha, alias, batch, prompt)
                marker = {key: packet[key] for key in ("call_id", "branch_freeze_sha256", "prompt_sha256")}
                budget.reserve(budget.DEFAULT_LEDGER, packet["call_id"], model, pro_cap)
                write_fixed(folder / f"attempt-{batch_id}.json", encode({**marker, "reserved_utc": now()}))
                started = perf_counter()
                usage = {}
                completed = False
                try:
                    try:
                        reply, metadata = run_subscription(packet["prompt"], model, freeze["timeout_seconds"], EFFORT)
                    except (OSError, RuntimeError, ValueError, LookupError, SubprocessError) as error:
                        packet["execution_error"] = f"{type(error).__name__}: {error}"
                    else:
                        response = reply.encode("utf-8")
                        completed = True
                        usage = metadata.get("usage", {})
                        packet.update(response=reply, response_sha256=digest(response), model_metadata=metadata)
                        write_fixed(folder / f"response-{batch_id}.txt", response)
                    packet["elapsed_seconds"] = round(perf_counter() - started, 3)
                    packet["finished_utc"] = now()
                    packet["rows"] = replay_packet(packet, context["cases"], "full", False)
                    envelope = response_envelope(packet, context["visible"])
                    if envelope is not None:
                        packet["batch_envelope_error"] = envelope
                    write_complete(folder / f"call-{batch_id}.json", encode(packet))
                finally:
                    budget.finish(budget.DEFAULT_LEDGER, packet["call_id"], completed, usage)


def observations(packet):
    if packet is None:
        return {}
    returned = isinstance(packet.get("response"), str)
    return {row["id"]: answer_row(row, returned) for row in packet["rows"]}


def pair_record(matched, metric):
    outcomes = ("neither_passes", "original_only", "revised_only", "both_pass")
    totals = Counter(dict.fromkeys(outcomes, 0))
    for original, changed in matched:
        totals[outcomes[2 * correct(original, metric) + correct(changed, metric)]] += 1
    return {"paired_cases": len(matched), "contingency": dict(totals),
            "revised_minus_original": (totals["revised_only"] - totals["original_only"]) / len(matched)
            if matched else None}


def replay(directory, freeze, freeze_sha, prompts, cohort, baselines):
    results, all_models = {}, {}
    for alias, model in MODELS.items():
        tally = Counter()
        original, changed = {}, {}
        states = {}
        usage = Counter()
        for batch in freeze["batches"]:
            batch_id = batch["batch_id"]
            original.update(observations(baselines[alias, batch_id]))
            state, packet = verified_call(directory, freeze_sha, alias, batch, cohort.batches[batch_id],
                                          prompts[batch["revised_prompt_path"]])
            tally[state] += 1
            states[batch_id] = state
            changed.update(observations(packet))
            if state == "returned":
                usage.update({key: value for key, value in packet["model_metadata"]["usage"].items()
                              if type(value) is int and value >= 0})
        all_models[alias] = (original, changed)
        common = [case for batch_id in BATCH_IDS for case in cohort.batches[batch_id]["cases"]
                  if case["id"] in changed and has_response(changed[case["id"]])
                  and has_response(original[case["id"]])]
        matched = [(original[case["id"]], changed[case["id"]]) for case in common]
        items = [("wave3", case, changed[case["id"]], original[case["id"]]) for case in common]
        results[alias] = {
            "model": model, "planned_batches": len(BATCH_IDS), "planned_cases": freeze["planned_cases_per_model"],
            "batch_states": states, "batch_state_counts": dict(tally),
            "usage_reported": dict(usage), "pairs": {metric: pair_record(matched, metric)
                                                   for metric in ("strict", "verdict")},
            "matched_gold_insufficient": insufficient_diagnostic(items, 5000, 113),
        }
    four_way_ids = [cid for cid in all_models["sol61"][0]
                    if all(cid in result and has_response(result[cid])
                           for pair in all_models.values() for result in pair)]
    gap = {}
    for metric in ("strict", "verdict"):
        original, revised = (sum(correct(all_models["sol62"][arm][cid], metric)
                                 - correct(all_models["sol61"][arm][cid], metric)
                                 for cid in four_way_ids) for arm in (0, 1))
        n = len(four_way_ids)
        gap[metric] = {"original_sol62_minus_sol61": original / n if n else None,
                       "revised_sol62_minus_sol61": revised / n if n else None,
                       "change_in_gap": (revised - original) / n if n else None}
    return {
        "branch_freeze_sha256": freeze_sha, "view": "full", "numeric_mode": "direct",
        "planned_calls": freeze["planned_calls"], "planned_cases_per_model": freeze["planned_cases_per_model"],
        "model_results": results, "four_way_joint_returned_cases": len(four_way_ids), "four_way_matched_gaps": gap,
        "interpretation": "Sensitivity against existing original replies on fixed batch positions. A single "
                          "additional draw per batch cannot isolate prompt effects from sampling variation.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify", "run", "replay"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--exchange", type=Path, default=EXCHANGE)
    parser.add_argument("--pro-cap", type=int, help="Authorized total calls in the project's shared subscription ledger.")
    args = parser.parse_args(argv)
    try:
        if args.action == "run":
            require(args.pro_cap is not None and args.pro_cap > 0, "Run requires an authorized positive --pro-cap.")
        directory = args.output.resolve()
        freeze, prompts, cohort, originals = design(args.exchange.resolve())
        if args.action == "prepare":
            prepare(directory, freeze, prompts)
        freeze_sha = verify_freeze(directory, freeze, prompts)
        if args.action == "run":
            launch(directory, freeze, freeze_sha, prompts, cohort, args.pro_cap)
        if args.action in ("run", "replay"):
            result = replay(directory, freeze, freeze_sha, prompts, cohort, originals)
        else:
            result = {"branch_freeze_sha256": freeze_sha, "output": str(directory),
                      "batches": list(BATCH_IDS), "models": MODELS,
                      "planned_calls": freeze["planned_calls"], "planned_cases_per_model": freeze["planned_cases_per_model"],
                      "verified_single_insertion_per_prompt": True}
        print(encode(result).decode("utf-8"), end="")
    except (OSError, RuntimeError, KeyError, TypeError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
