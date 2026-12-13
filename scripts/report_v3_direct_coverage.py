"""Replay the six-cohort V3 direct matrix from local archives and print coverage JSON."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import time
from typing import Optional

sys.dont_write_bytecode = True

from import_claude_delivery import (
    checked_member, load_attempts, load_command, load_complete, make_study_context,
    score_batch, validate_provider_settings,
)
from publish_v3_evaluation_spec import ARCHIVE_MODELS, COHORTS, PROJECT
from report_ai_galaxy import archive_batch
from report_neutral_v3 import read_idle_run, replay_packet, verify_configuration


GPT_MODELS = {**ARCHIVE_MODELS, "terra": "gpt-6.1-terra"}
CLAUDE_MODELS = ("claude-sonnet-5-5", "claude-opus-5-5")
QWEN_MODEL = "qwen3.8-flash"
DEEPSEEK_MODEL = "deepseek-v4.1-flash-1017"
API_MODELS = (QWEN_MODEL, DEEPSEEK_MODEL)
GLM_MODEL = "glm-5.3-flash"
API_MAX_TOKENS = 16384
VERDICT_CLASSES = ("valid", "invalid", "insufficient")
# The original Qwen timeout was recovered before the canonical retry archive existed.
HISTORICAL_API_RETRY = ("scb-v3-challenge-36-opaque-direct", QWEN_MODEL, "001")
CALL_NAME = re.compile(r"call-(\d{3})\.json\Z")


def api_model_ids(include_glm=False):
    return (*API_MODELS, GLM_MODEL) if include_glm else API_MODELS


def fail_if(condition, message):
    if condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return sha256(data).hexdigest()


@dataclass(frozen=True)
class Observation:
    state: str
    returned: bool = False
    grade: Optional[dict] = None
    nonempty_text: bool = False


@dataclass
class Condition:
    name: str
    provenance: dict = field(default_factory=dict)
    rows: dict = field(default_factory=dict)
    batches: dict = field(default_factory=dict)
    attempts: Counter = field(default_factory=Counter)

    def observe(self, batch_id, ids, observations, detail):
        fail_if(batch_id in self.batches or self.rows.keys() & set(ids), f"Duplicate batch {batch_id}.")
        fail_if(len(ids) != len(observations), f"Coverage rows do not match the size of batch {batch_id}.")
        self.rows.update(zip(ids, observations))
        self.batches[batch_id] = detail


@dataclass(frozen=True)
class Cohort:
    directory: Path
    name: str
    version: str
    freeze: dict
    freeze_hash: str
    manifest: dict
    manifest_hash: str
    config: dict
    batches: dict
    scorers: tuple

    @property
    def cases(self):
        return [case for batch in self.batches.values() for case in batch["cases"]]


def cohort_context(name, exchange):
    freeze_name, _, count = COHORTS[name]
    directory = PROJECT / "runs" / f"comparison-v3-{name}"
    version = f"scb-v3-{name}-{count}-opaque-direct"
    freeze_bytes = (directory / freeze_name).read_bytes()
    config, batches, manifest_hash, *scorers = make_study_context(directory, exchange, version)
    manifest_bytes = (exchange / "spec" / version / "manifest.json").read_bytes()
    fail_if(digest(manifest_bytes) != manifest_hash, "Public manifest changed during verification.")
    fail_if(len(config["case_ids"]) != count, f"Unexpected case count in {name}.")
    return Cohort(directory, name, version, json.loads(freeze_bytes), digest(freeze_bytes),
                  json.loads(manifest_bytes), manifest_hash, config, batches, tuple(scorers))


def answer_row(row, returned, nonempty_text=None):
    if nonempty_text is None:
        nonempty_text = returned
    if "execution_error" in row:
        return Observation("transport_failure", returned, nonempty_text=nonempty_text)
    if "model_violation" in row:
        return Observation("tool_policy_violation", returned, nonempty_text=nonempty_text)
    if "parse_error" in row:
        omitted = row["parse_error"] == "The batch response omitted this case."
        return Observation("omitted_case" if omitted else "parse_failure", returned, nonempty_text=nonempty_text)
    return Observation("parsed", returned, row["score"], nonempty_text=nonempty_text)


def add_packet(condition, batch_id, batch, packet, source):
    response = packet.get("response")
    returned = isinstance(response, str)
    nonempty_text = returned and bool(response.strip())
    rows = [answer_row(row, returned, nonempty_text) for row in packet["rows"]]
    condition.observe(batch_id, batch["ids"], rows, {
        "source": source, "returned_text": returned,
        "nonempty_assistant_text": nonempty_text,
        "envelope_error": "batch_envelope_error" in packet,
        "case_states": dict(Counter(row.state for row in rows)),
        "prompt_sha256": digest(batch["prompt"]),
    })


def gpt_coverage(cohort, alias, model):
    name = f"{alias}-joint-full"
    path = cohort.directory / name
    extra = cohort.directory / f"{name}-supplemental-freeze.json"
    primary = (model in cohort.freeze.get("models", []) if cohort.name == "neutral" else
               alias != "terra" if cohort.name == "fresh" else
               cohort.freeze["conditions"].get(name) == model)
    condition = Condition("gpt_primary_direct" if primary else "gpt_supplemental_direct", {
        "path": str(path), "requested_model": model, "requested_effort": cohort.config["effort"],
        "prompt_protocol": cohort.config["prompt_protocol"], "source_hashes_verified": True,
        "registration": "primary_freeze" if primary else "supplemental_freeze",
    })
    if not primary and extra.is_file():
        expected = {
            "base_freeze_sha256": cohort.freeze_hash, "model": model, "view": "full", "numeric_mode": "direct",
            "effort": cohort.config["effort"],
            "prompt_sha256": [digest(batch["prompt"]) for batch in cohort.batches.values()],
        }
        fail_if(read(extra) != expected, f"Supplemental registration differs: {extra}.")
        condition.provenance["supplemental_freeze"] = str(extra)
    config_path = path / "config.json"
    if not config_path.is_file():
        return condition
    fail_if(not primary and not extra.is_file(), f"Supplemental GPT condition lacks its registration: {path}.")
    cfg = read(config_path)
    verify_configuration(cfg, cohort.config["source_hashes"], cohort.cases, model,
                         cohort.config["seed"], "joint-full", cohort.config["effort"], cohort.config["batch_size"])
    for key in ("expected_batches", "timeout_seconds", "local_output_token_cap"):
        fail_if(cfg.get(key) != cohort.config[key], f"Archived GPT setting {key} differs: {path}.")
    if not isinstance(cfg.get("run_id"), str) or not cfg["run_id"]:
        raise ValueError(f"Missing GPT run identifier: {path}.")
    condition.provenance["run_id"] = cfg["run_id"]
    attempts = set()
    with read_idle_run(path) as idle:
        condition.provenance["writer_active"] = not idle
        for archive in sorted(path.glob("call-*.json")):
            match = CALL_NAME.fullmatch(archive.name)
            batch_id = match[1] if match else None
            fail_if(batch_id not in cohort.batches, f"Unexpected GPT archive {archive}.")
            batch = cohort.batches[batch_id]
            packet = read(archive)
            call_prefix = f"{cfg['run_id']}-{batch_id}"
            fail_if(packet["backend"] != "codex" or packet["cases"] != batch["ids"]
                    or packet["prompt"].encode() != batch["prompt"]
                    or not (packet["call_id"] == call_prefix or packet["call_id"].startswith(call_prefix + "-")),
                    f"Incorrect GPT request identity or prompt: {archive}.")
            metadata = packet.get("model_metadata", {})
            fail_if("execution_error" not in packet and (metadata.get("model"), metadata.get("effort")) !=
                    (model, cohort.config["effort"]), f"GPT request metadata differs: {archive}.")
            fail_if(replay_packet(packet, batch["cases"], "full", False) != packet["rows"],
                    f"Raw GPT response does not replay: {archive}.")
            add_packet(condition, batch_id, batch, packet, str(archive))
            if "execution_error" in packet:
                attempts.add(packet["call_id"])
        # These are retry history copies. Deduplicate the current failure while a retry is in flight.
        for archive in (path / "transport-history").glob("*.json"):
            try:
                packet = read(archive)
            except json.JSONDecodeError:
                if idle or not recently_written(archive):
                    raise
                condition.provenance["transport_history_still_writing"] = True
                continue
            fail_if("execution_error" not in packet or not packet["call_id"].startswith(cfg["run_id"] + "-"),
                    f"Non-transport or foreign attempt in GPT retry history: {archive}.")
            attempts.add(packet["call_id"])
    condition.attempts["transport_failures_including_history"] = len(attempts)
    return condition


def claude_coverage(cohort, exchange, model):
    root = cohort.directory / "claude-imports" / cohort.version / model
    condition = Condition("claude_desktop_subagent_exploratory", {
        "path": str(root), "requested_model": model, "formal_pairing_eligible": False,
        "closed_tool_policy_verified": False, "imports": [],
    })
    selected = {}
    for imported in sorted(p for p in root.glob("*") if p.is_dir() and not p.name.startswith(".")):
        meta = read(imported / "import-record.json")
        cfg = read(imported / "config.json")
        fail_if(any(cfg.get(k) != v for k, v in cohort.config.items() if k != "prompt_protocol")
                or cfg.get("run_id") != imported.name or cfg.get("model") != model
                or cfg.get("prompt_protocol") != cohort.config["prompt_protocol"] + "-subagent-deviated"
                or cfg.get("backend") != "claude-subagent-deviated" or cfg.get("route") != "subagent"
                or cfg.get("formal_pairing_eligible") is not False,
                f"Claude import does not identify the exploratory desktop route: {imported}.")
        prefix = f"deliveries/{cohort.version}/{model}/{imported.name}"
        complete_bytes, complete = load_complete(exchange, prefix, model, imported.name,
                                               cohort.manifest_hash, cohort.version)
        command_bytes, command = load_command(exchange, complete, meta["command_id"], cfg, cohort.batches)
        fail_if(meta.get("spec_version") != cohort.version or meta.get("manifest_sha256") != cohort.manifest_hash
                or meta.get("complete_sha256") != digest(complete_bytes)
                or meta.get("command_sha256") != digest(command_bytes)
                or complete_bytes != (imported / "COMPLETE.json").read_bytes()
                or command_bytes != (imported / "COMMAND.json").read_bytes()
                or command.get("route") != "subagent" or meta.get("route") != "subagent"
                or meta.get("formal_pairing_eligible") is not False
                or meta.get("closed_tool_policy_verified") is not False
                or cfg.get("command_id") != command["command_id"]
                or cfg.get("provider_settings") != complete["provider_settings"]
                or cfg.get("interface") != complete["interface"]
                or meta.get("provider_settings") != complete["provider_settings"]
                or meta.get("interface") != complete["interface"] or meta.get("tool_policy") != complete["tool_policy"],
                f"Claude import provenance disagrees with the authorized delivery: {imported}.")
        validate_provider_settings(complete, model, "subagent")
        attempts = load_attempts(exchange, prefix, complete, cohort.batches, set(command["batch_ids"]), "subagent")
        for batch_id, by_attempt in attempts.items():
            if not by_attempt:
                continue
            ordered = [by_attempt[key] for key in sorted(by_attempt)]
            chosen = next((entry for entry in ordered if entry.info["status"] == "ok"), ordered[-1])
            inventory = meta["inventory"][batch_id]
            fail_if(inventory["recorded_attempts"] != sorted(by_attempt)
                    or inventory["selected_attempt"] != chosen.info["attempt"]
                    or inventory["selected_status"] != chosen.info["status"],
                    f"Claude selected attempt differs: {imported}/{batch_id}.")
            for attempt in ordered:
                info = attempt.info
                archive = f"attempts/{batch_id}-{info['attempt']:03d}"
                checked_member(imported, archive + ".request.txt", info["request_sha256"])
                checked_member(imported, archive + ".provider.raw", info["provider_record_sha256"])
                if attempt.response is not None:
                    checked_member(imported, archive + ".response.txt", info["response_sha256"])
                condition.attempts[info["status"]] += 1
            path = imported / f"call-{batch_id}.json"
            packet = read(path)
            fail_if(packet != score_batch(cohort.batches[batch_id], chosen, cfg, *cohort.scorers[:4]),
                    f"Imported Claude response does not replay: {path}.")
            returned = chosen.info["status"] == "ok"
            if batch_id in selected:
                old_returned = selected[batch_id][0]
                fail_if(returned and old_returned, f"Claude batch {batch_id} has multiple returned replies: {root}.")
                if old_returned:
                    continue
            selected[batch_id] = (returned, packet, path)
        fail_if(set(meta["inventory"]) != {k for k, values in attempts.items() if values}
                or {p.name for p in imported.glob("call-*.json")} != {f"call-{k}.json" for k in meta["inventory"]},
                f"Claude batch inventory differs from archived call files: {imported}.")
        condition.provenance["imports"].append({
            "path": str(imported), "command_id": command["command_id"], "complete_sha256": meta["complete_sha256"],
            "authorized_batch_ids": command["batch_ids"], "attempted_batch_ids": sorted(meta["inventory"]),
            "raw_transcripts_verified": True,
        })
    for batch_id, (_, packet, path) in sorted(selected.items()):
        add_packet(condition, batch_id, cohort.batches[batch_id], packet, str(path))
    deliveries = exchange / "deliveries" / cohort.version / model
    condition.provenance["completed_deliveries_awaiting_import"] = sorted(
        p.parent.name for p in deliveries.glob("*/COMPLETE.json") if not (root / p.parent.name).is_dir())
    return condition


def recently_written(path):
    try:
        return time.time() - path.stat().st_mtime <= 3
    except FileNotFoundError:
        return False


def api_attempt(cohort, run, folder, model, batch_id, parts, parse_answer, stream):
    directory = folder / batch_id
    try:
        if stream is None and directory.is_dir():
            request = read(directory / "request.json")
            fail_if(not isinstance(request, dict), f"API request must be a JSON object: {directory}.")
            stream = request.get("stream") is True
        archive, answer = archive_batch(run, folder, model, batch_id, parts, cohort.manifest,
                                        cohort.manifest_hash, parse_answer, API_MAX_TOKENS, bool(stream))
        return archive, answer, bool(stream)
    except (FileNotFoundError, json.JSONDecodeError):
        # The gateway writes its initial request and final status without an atomic rename.
        if not any(recently_written(p) for p in (directory, directory / "request.json", directory / "status.json")):
            raise
        return {"state": "archive_still_writing"}, None, stream


def api_provider_envelopes(path):
    if path.suffix != ".sse":
        return (read(path),)
    payloads = (line[5:].strip() for line in path.read_bytes().splitlines() if line.startswith(b"data:"))
    events = tuple(json.loads(payload) for payload in payloads if payload and payload != b"[DONE]")
    fail_if(not events, "The stream contains no verifiable provider event.")
    return events


def provider_contains_reply(body):
    if not isinstance(body, dict) or any(body.get(key) for key in ("output", "text", "content")):
        return True
    choices = body.get("choices") or []
    if not isinstance(choices, list):
        return True
    for choice in choices:
        if not isinstance(choice, dict) or choice.get("text") or choice.get("finish_reason") in ("tool_calls", "function_call"):
            return True
        for key in ("message", "delta"):
            part = choice.get(key) or {}
            if not isinstance(part, dict) or any(part.get(field) for field in (
                "content", "reasoning_content", "tool_calls", "function_call", "refusal",
            )):
                return True
    return False


def retry_blocker(initial, primary_archive):
    if primary_archive["state"] not in ("transport_failure", "provider_failure"):
        return "Initial request lacks a verified terminal failure before a returned reply."
    if "response_sha256" in primary_archive or (initial / "response.txt").exists():
        return "Initial archive contains an assistant reply."
    status = read(initial / "status.json")
    if status.get("parsed_cases") or (primary_archive["state"] == "transport_failure"
                                     and (status.get("returned_model") or status.get("parse_error"))):
        return "Initial status records a model reply or a parsing result."
    if status.get("provider_body_capture") == "withheld":
        return "The original provider body was withheld, so absence of a reply cannot be verified."
    # A provider error body without model content can still qualify. An undecodable archive cannot
    # certify the absence of an earlier reply.
    for name in ("provider-response.json", "provider-response.sse", "decoded-response.json"):
        path = initial / name
        if not path.is_file():
            continue
        try:
            bodies = api_provider_envelopes(path)
        except ValueError:
            return "Initial provider body cannot establish absence of model content."
        if any(provider_contains_reply(body) for body in bodies):
            return "Initial provider archive contains or may contain model content."
    http_status = status.get("http_status")
    if primary_archive["state"] == "transport_failure" and type(http_status) is int and 200 <= http_status < 300:
        return "The interrupted provider response began with HTTP success and may have contained model content."
    return None


def retry_after_initial(initial, retry):
    primary = read(initial / "status.json")
    later = read(retry / "status.json")
    # The wall-clock start stamps have one-second precision.
    primary_end = datetime.fromisoformat(primary["started_utc"]) + timedelta(seconds=primary["elapsed_seconds"])
    return datetime.fromisoformat(later["started_utc"]) + timedelta(seconds=1) >= primary_end


def api_attempt_detail(archive, directory, stream, role):
    usage = archive.get("usage", {})
    return {
        **{k: v for k, v in archive.items() if k not in ("usage", "proxy_route")},
        "source": str(directory), "request_stream": stream, "attempt_role": role,
        "network_route": ("direct" if archive["proxy_route"] == "direct" else "other recorded route")
        if archive.get("proxy_route") else None,
        "completion_tokens_reported": usage.get("completion_tokens"),
    }


def framing(stream):
    if stream is None:
        return "not_yet_verified"
    return "stream" if stream else "nonstream"


def api_retry_location(api_root, version, model, batch_id):
    retry_run = api_root.parent / "comparison-ai-galaxy-v3-transport-retries"
    canonical = retry_run / model / "direct-16k" / version
    locations = [(retry_run, canonical)] if (canonical / batch_id).is_dir() else []
    if (version, model, batch_id) == HISTORICAL_API_RETRY:
        sensitivity = api_root.parent / "comparison-ai-galaxy-sensitivity"
        historical = sensitivity / model / "stream-retry-001"
        if (historical / batch_id).is_dir():
            locations.append((sensitivity, historical))
    fail_if(len(locations) > 1, f"Multiple API retry archives for {version}/{model}/{batch_id}.")
    return locations[0] if locations else None


def api_coverage(cohort, api_root, model):
    root = api_root / model / "direct-16k" / cohort.version
    canonical_stream = None if model in (QWEN_MODEL, GLM_MODEL) else False
    condition = Condition("api_native_direct_16384", {
        "path": str(root), "requested_model": model, "max_output_tokens_requested": API_MAX_TOKENS,
        "reasoning": "gateway_default", "requested_tools": [],
        "canonical_framings": ["nonstream", "stream"] if canonical_stream is None else ["nonstream"],
        "returned_models": [], "prompt_format": "single user message", "transport_retries": [],
    })
    returned_models = set()
    framing_cases, framing_attempts = defaultdict(list), defaultdict(Counter)
    alias_fn, map_evidence, parse_answer, score = cohort.scorers[:4]
    for batch_id, batch in cohort.batches.items():
        parts = batch["cases"], batch["visible"], batch["prompt"]
        archive, answer, actual_stream = api_attempt(cohort, api_root, root, model, batch_id, parts,
                                                     parse_answer, canonical_stream)
        initial = root / batch_id
        selected = api_attempt_detail(archive, initial, actual_stream, "initial")
        attempts = [] if archive["state"] == "unsubmitted" else [selected]
        location = api_retry_location(api_root, cohort.version, model, batch_id)
        if location is not None:
            retry_run, retry_folder = location
            retry_dir = retry_folder / batch_id
            retry_stream = True if model == QWEN_MODEL else None
            retry_record = {"batch_id": batch_id, "source": str(retry_dir), "request_stream": retry_stream,
                            "selected": False, "blocked_by": retry_blocker(initial, archive),
                            "initial_state": archive["state"]}
            condition.provenance["transport_retries"].append(retry_record)
            if retry_record["blocked_by"] is None:
                retry, retry_answer, retry_stream = api_attempt(cohort, retry_run, retry_folder, model, batch_id,
                                                                parts, parse_answer, retry_stream)
                attempt = api_attempt_detail(retry, retry_dir, retry_stream, "transport_retry")
                attempts.append(attempt)
                retry_record.update(state=retry["state"], request_stream=retry_stream)
                if "status_sha256" in retry:
                    fail_if(not retry_after_initial(initial, retry_dir),
                            f"API retry precedes the initial terminal outcome: {retry_dir}.")
                    condition.attempts[f"retained_{archive['state']}_attempts"] += 1
                    archive, answer, selected = retry, retry_answer, attempt
                    retry_record["selected"] = True
        state = archive["state"]
        if state == "unsubmitted":
            continue
        returned = "response_sha256" in archive
        nonempty_text = archive.get("nonempty_assistant_text", False)
        if isinstance(archive.get("returned_model"), str):
            returned_models.add(archive["returned_model"])
        rows = []
        for case, visible in zip(batch["cases"], batch["visible"]):
            if state == "evaluated":
                aliases = {a: item["id"] for a, item in alias_fn(case).items()}
                grade = score(case, map_evidence(answer[visible], aliases), "full")
                rows.append(Observation("parsed", returned, grade, nonempty_text=nonempty_text))
            else:
                rows.append(Observation(state, returned, nonempty_text=nonempty_text))
        condition.observe(batch_id, batch["ids"], rows, {
            **selected, "envelope_error": state == "envelope_failure", "transport_attempts": attempts,
        })
        framing_cases[framing(selected["request_stream"])].extend(batch["cases"])
        for attempt in attempts:
            framing_attempts[framing(attempt["request_stream"])][attempt["state"]] += 1
        condition.attempts.update(attempt["state"] for attempt in attempts)
    condition.provenance["returned_models"] = sorted(returned_models)
    condition.provenance["returned_model_matches_request"] = returned_models == {model} if returned_models else None
    condition.provenance["coverage_by_selected_framing"] = {
        mode: counts(group, condition.rows) for mode, group in sorted(framing_cases.items())
    }
    condition.provenance["attempt_states_by_framing"] = dict(sorted(framing_attempts.items()))
    return condition


def counts(cases, rows):
    states, correct, assessed = Counter(), Counter(), Counter()
    targets, verdict_confusion = Counter(), defaultdict(Counter)
    returned = nonempty = 0
    for case in cases:
        row = rows.get(case["id"], Observation("unsubmitted"))
        states[row.state] += 1
        returned += row.returned
        nonempty += row.nonempty_text
        gold = case["gold"]
        if case.get("numeric_target") is not None:
            targets["numeric_result"] += 1
            targets["calculable" if gold.get("numeric_result") is not None else "correct_null"] += 1
        prediction = "unscored"
        if row.grade is not None:
            grade = row.grade
            checks = {**grade["checks"], "strict": grade["strict_pass"], "verdict_and_repair": grade["verdict_and_repair"]}
            if "numeric_result" in checks:
                label = "calculable" if gold.get("numeric_result") is not None else "correct_null"
                checks[label] = checks["numeric_result"]
            if checks["format"] and grade["predicted_verdict"] in VERDICT_CLASSES:
                prediction = grade["predicted_verdict"]
            for key, passed in checks.items():
                assessed[key] += 1
                correct[key] += int(passed)
        verdict_confusion[gold["verdict"]][prediction] += 1

    planned = len(cases)
    fields = ("strict", "verdict", "repair", "verdict_and_repair", "evidence_coverage", "evidence_precision",
              "format", "numeric_result", "calculable", "correct_null")
    score_counts = {}
    for field in fields:
        denominator = targets[field] if field in {"numeric_result", "calculable", "correct_null"} else planned
        score_counts[field] = {"correct": correct[field], "assessed": assessed[field], "planned_eligible": denominator,
                               "rate_assessed": correct[field] / assessed[field] if assessed[field] else None,
                               "rate_planned": correct[field] / denominator if denominator else None}
    f1 = []
    for label in VERDICT_CLASSES:
        n = sum(verdict_confusion[label].values())
        tp = verdict_confusion[label][label]
        fp = sum(verdict_confusion[other][label] for other in VERDICT_CLASSES if other != label)
        if n:
            f1.append(2 * tp / (n + tp + fp))
    return {
        "planned": planned, "attempted": planned - sum(states[k] for k in (
            "unsubmitted", "archive_still_writing", "unverified")), "returned_text": returned,
        "nonempty_assistant_text": nonempty,
        "parsed": states["parsed"], "pending": states["pending"], "unsubmitted": states["unsubmitted"],
        "archive_still_writing": states["archive_still_writing"], "unverified": states["unverified"],
        "transport_failed": states["transport_failure"], "provider_failed": states["provider_failure"],
        "parse_or_envelope_failed": sum(states[x] for x in ("parse_failure", "envelope_failure", "omitted_case")),
        "format_failed_after_parse": assessed["format"] - correct["format"],
        "model_policy_violations": states["tool_policy_violation"], "strict_correct": correct["strict"],
        "strict_rate_planned": correct["strict"] / planned if planned else None,
        "strict_rate_returned": correct["strict"] / returned if returned else None,
        "case_states": dict(sorted(states.items())),
        "scores": score_counts,
        "format_qualified_verdict_confusion_planned": {k: dict(v) for k, v in verdict_confusion.items()},
        "format_qualified_verdict_macro_f1_planned": sum(f1) / len(f1) if f1 else None,
    }


def report(exchange, api_root, *, include_glm=False):
    api_models = api_model_ids(include_glm)
    cohorts = [cohort_context(name, exchange) for name in COHORTS]
    total_cases = [case for cohort in cohorts for case in cohort.cases]
    prospective = [case for cohort in cohorts if cohort.name != "neutral" for case in cohort.cases]
    fail_if(len(total_cases) != 400 or len({c["id"] for c in total_cases}) != 400 or len(prospective) != 310,
            "The V3 coverage matrix must contain 400 distinct cases, including 310 across the new cohorts.")
    matrix, overall = {}, defaultdict(dict)
    overall_api_framing = defaultdict(lambda: defaultdict(list))
    overall_api_attempts = defaultdict(lambda: defaultdict(Counter))
    errors = []
    for cohort in cohorts:
        settings = {model: (gpt_coverage, (cohort, alias, model)) for alias, model in GPT_MODELS.items()}
        settings.update({m: (claude_coverage, (cohort, exchange, m)) for m in CLAUDE_MODELS})
        settings.update({m: (api_coverage, (cohort, api_root, m)) for m in api_models})
        conditions = {}
        for model, (load, args) in settings.items():
            try:
                condition = load(*args)
            except (OSError, ValueError, KeyError, TypeError) as error:
                errors.append({"cohort": cohort.name, "model": model, "error": str(error)})
                conditions[model] = {"status": "integrity_error", "planned_cases": len(cohort.cases)}
                overall[model].update({case["id"]: Observation("unverified") for case in cohort.cases})
                continue
            coverage = counts(cohort.cases, condition.rows)
            overall[model].update(condition.rows)
            if model in api_models:
                for batch_id, detail in condition.batches.items():
                    overall_api_framing[model][framing(detail["request_stream"])].extend(
                        cohort.batches[batch_id]["cases"])
                for mode, states in condition.provenance["attempt_states_by_framing"].items():
                    overall_api_attempts[model][mode].update(states)
            pending_retry = any(r.get("state") in ("pending", "archive_still_writing")
                                for r in condition.provenance.get("transport_retries", []))
            in_progress = (coverage["pending"] or coverage["archive_still_writing"] or pending_retry
                           or condition.provenance.get("writer_active"))
            phase = ("complete" if coverage["returned_text"] == len(cohort.cases) else
                     "in_progress" if in_progress else
                     "partial" if coverage["attempted"] else "unsubmitted")
            conditions[model] = {
                "status": phase, "condition": condition.name, "provenance": condition.provenance,
                "coverage": coverage, "attempt_counts": dict(condition.attempts),
                "planned_batches": len(cohort.batches), "archived_batches": len(condition.batches),
                "batches_with_envelope_errors": sum(item["envelope_error"] for item in condition.batches.values()),
                "batch_ids_without_archived_request": sorted(set(cohort.batches) - condition.batches.keys()),
                "batches": condition.batches,
            }
        matrix[cohort.name] = {"spec_version": cohort.version, "manifest_sha256": cohort.manifest_hash,
                               "freeze_sha256": cohort.freeze_hash, "conditions": conditions}
    models = [*GPT_MODELS.values(), *CLAUDE_MODELS, *api_models]
    return {
        "as_of_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "design": {"cases_per_model": 400, "cohorts": list(COHORTS), "models": models,
                   "planned_case_model_slots": 400 * len(models), "api_formal_token_cap": API_MAX_TOKENS,
                   "claude_desktop_results_are_exploratory": True,
                   "api_retry_rule": "An approved retry can replace a terminal provider or transport failure before model content. Streamed requests remain flagged.",
                   "scoring_coverage": "GPT and Claude record case omissions. API scoring requires the exact batch envelope."},
        "cohorts": matrix,
        "by_model": {m: {**counts(total_cases, overall[m]),
                        "integrity_error_cohorts": [e["cohort"] for e in errors if e["model"] == m],
                        **({"api_coverage_by_selected_framing": {
                            mode: counts(group, overall[m]) for mode, group in sorted(overall_api_framing[m].items())
                        }, "api_attempt_states_by_framing": dict(sorted(overall_api_attempts[m].items()))}
                           if m in api_models else {})} for m in models},
        "by_model_310_new_cases": {m: counts(prospective, overall[m]) for m in models},
        "integrity_errors": errors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exchange", type=Path, default=PROJECT.with_name(PROJECT.name + "-claude-exchange"))
    parser.add_argument("--api-root", type=Path, default=PROJECT / "runs" / "comparison-ai-galaxy-v3")
    parser.add_argument("--include-glm", action="store_true", help="Include the optional GLM 5.3 Flash archive.")
    args = parser.parse_args()
    try:
        result = report(args.exchange.resolve(), args.api_root.resolve(), include_glm=args.include_glm)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"error: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 2 if result["integrity_errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
