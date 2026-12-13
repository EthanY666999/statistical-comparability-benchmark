"""Verify and import a completed Claude exchange delivery without invoking models."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
import fcntl
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import stat
import sys
from tempfile import mkdtemp
from typing import Optional

from report_validation_repetition import opaque_prompt


PROJECT = Path(__file__).resolve().parents[1]
VERSION = "scb-120-v1.0.0-opaque-direct"
PROTOCOL = "measurements-v4-opaque-ids"
REQUEST_LIMIT = 16 * 1024 * 1024
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
PRIVATE_KEYS = {
    "authorization", "x_api_key", "api_key", "apikey", "access_token", "refresh_token",
    "client_secret", "claude_oauth_token", "claude_code_oauth_token", "anthropic_api_key",
    "anthropic_auth_token", "auth_token", "session_token", "cookie", "set_cookie", "password",
}
TOKEN_PATTERN = re.compile(r"(?:\bsk-ant-[A-Za-z0-9_-]{25,}|\bBearer\s+[A-Za-z0-9_.-]{25,})", re.I)
TOOL_TYPES = {"tool_use", "server_tool_use", "mcp_tool_use", "tool_result", "function_call", "tool_call"}


@dataclass(frozen=True)
class VerifiedAttempt:
    info: dict
    request: bytes
    response: Optional[bytes]
    provider: bytes
    tool_violation: bool
    provider_text_present: bool
    closed_tool_evidence: str
    detected_tools: tuple
    provider_text_matches: Optional[bool]

    @property
    def closed_tools_verified(self):
        return self.closed_tool_evidence == "claude_code_init_empty_tools_and_mcp"


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def safe_id(value, field):
    require(isinstance(value, str) and SAFE_ID.fullmatch(value), f"Invalid {field}.")
    return value


def text(value, field):
    require(isinstance(value, str) and bool(value.strip()), f"{field} must be nonempty text.")
    return value


def fields(record, required, field, *, exact=False):
    require(isinstance(record, dict) and set(required) <= record.keys(),
            f"{field} is missing required fields.")
    if exact:
        require(set(record) == set(required), f"{field} has unexpected fields.")
    return record


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "Repeated JSON field.")
        result[key] = value
    return result


def finite_float(value):
    number = float(value)
    require(math.isfinite(number), "Non-finite JSON number.")
    return number


def decode_json(data):
    return json.loads(data.decode("utf-8"), object_pairs_hook=unique_pairs,
                      parse_float=finite_float,
                      parse_constant=lambda value: finite_float(value))


def member(root, relative):
    """Use no-follow directory descriptors so a child path cannot escape its root."""
    require(isinstance(relative, str) and len(relative) <= 512 and relative.isprintable()
            and "\\" not in relative, "Unsafe relative artifact path.")
    parts = relative.split("/")
    require(all(part and part not in (".", "..") for part in parts), "Unsafe relative artifact path.")
    directory_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY
    with ExitStack() as stack:
        parent = os.open(root, directory_flags)
        stack.callback(os.close, parent)
        for part in parts[:-1]:
            parent = os.open(part, directory_flags, dir_fd=parent)
            stack.callback(os.close, parent)
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            require(stat.S_ISREG(info.st_mode) and info.st_size <= REQUEST_LIMIT,
                    "Artifact must be a regular file within the size limit.")
            data = stream.read(REQUEST_LIMIT + 1)
            require(len(data) <= REQUEST_LIMIT, "Artifact exceeds the size limit.")
            return data


def checked_member(root, path, expected):
    require(isinstance(expected, str) and SHA256.fullmatch(expected), "Invalid artifact SHA-256.")
    data = member(root, path)
    require(digest(data) == expected, "Artifact SHA-256 does not match the completion record.")
    return data


def no_credentials(value):
    if isinstance(value, dict):
        for key, item in value.items():
            normalized = re.sub(r"[^a-z0-9]+", "_", key.lower()).strip("_")
            if normalized in PRIVATE_KEYS:
                require(item is None or (isinstance(item, str) and item.lower()
                        in {"", "[redacted]", "redacted", "<redacted>", "***"}),
                        "Provider metadata contains an unredacted credential field.")
            no_credentials(item)
    elif isinstance(value, list):
        for item in value:
            no_credentials(item)
    elif isinstance(value, str):
        require(not TOKEN_PATTERN.search(value), "Provider artifact contains a credential-like value.")


def provider_records(raw):
    try:
        records = decode_json(raw)
    except json.JSONDecodeError:
        records = [decode_json(line) for line in raw.splitlines() if line.strip()]
    require(isinstance(records, dict) or
            (isinstance(records, list) and records and all(isinstance(item, dict) for item in records)),
            "Provider record must contain JSON objects.")
    no_credentials(records)
    return records


def provider_signals(records):
    replies, messages, tools, capabilities = [], [], set(), []

    def visit(node):
        if isinstance(node, list):
            for item in node:
                visit(item)
        elif isinstance(node, dict):
            tag = node.get("type")
            if isinstance(tag, str) and (tag in TOOL_TYPES or tag.endswith("_tool_use")):
                tools.add(tag)
            if node.get("stop_reason") == "tool_use":
                tools.add("tool_use")
            if node.get("tool_calls"):
                tools.add("provider_tool_calls")
            if tag == "system" and node.get("subtype") == "init":
                capabilities.append(node.get("tools") == [] and node.get("mcp_servers") == [])
            if node.get("role") == "assistant" and isinstance(node.get("content"), list):
                blocks = [block["text"] for block in node["content"]
                          if isinstance(block, dict) and block.get("type") == "text"
                          and isinstance(block.get("text"), str)]
                if blocks:
                    messages.append("".join(blocks))
            if tag == "result" and isinstance(node.get("result"), str):
                replies.append(node["result"])
            for value in node.values():
                visit(value)

    visit(records)
    return replies or messages, sorted(tools), capabilities


def make_study_context(study, exchange, version=VERSION):
    safe_id(version, "specification version")
    legacy = version == VERSION
    neutral = version == "scb-v3-neutral-90-opaque-direct"
    freeze_bytes = member(study, "neutral-rewrite-freeze.json" if neutral else "freeze.json")
    freeze = decode_json(freeze_bytes)
    frozen = study / "frozen-code" if legacy else PROJECT
    sources = freeze["data_sha256"] if legacy else freeze["files"]
    hashes = freeze["scoring_and_runner_sha256"] if legacy else freeze.get("runner_sha256", {})
    effort = freeze["reasoning_effort"] if legacy else freeze["effort"]
    count = freeze["case_count"] if legacy else freeze.get("count", freeze.get("evaluated_cases"))
    for path, expected in {**sources, **hashes}.items():
        checked_member(frozen, path, expected)
    sys.path.insert(0, str(frozen))
    from comparison_bench.__main__ import _map_evidence
    from comparison_bench.dataset import evidence_aliases, load_cases, prompt_for_batch
    from comparison_bench.metrics import score, summarize
    from comparison_bench.transport import parse_answer

    prefix = f"spec/{version}"
    manifest_bytes = member(exchange, f"{prefix}/manifest.json")
    manifest = fields(decode_json(manifest_bytes), (
        "spec_version", "view", "numeric_mode", "model_visible_case_id_rule", "model_settings",
        "official_freeze_hash", "expected_cases", "expected_batches", "cohorts", "batches",
    ), "manifest")
    mapping = fields(decode_json(member(study, f"exchange-mappings/{version}.json")), (
        "spec_version", "manifest_sha256", "source_hashes", "official_freeze_hash",
        "seed", "batch_size", "reasoning_effort", "batches",
    ), "private mapping", exact=True)
    settings = fields(manifest["model_settings"], (
        "reasoning_effort_requested", "timeout_seconds", "tools", "batch_size", "case_order_seed", "retries_policy",
    ), "manifest model settings")
    view = "full" if legacy else freeze.get("view", "full")
    verdict_only = bool(freeze.get("verdict_only", False)) and not legacy
    require(view == "full" or (view == "question-only" and verdict_only), "Unsupported experimental view.")
    require(manifest.get("evaluation_target") == ("verdict-only" if verdict_only else None),
            "Exchange response fields differ from the frozen protocol.")
    require(manifest["spec_version"] == mapping["spec_version"] == version and manifest["view"] == view
            and manifest["numeric_mode"] == "direct", "Exchange version or evaluation mode differs.")
    text(manifest["model_visible_case_id_rule"], "model_visible_case_id_rule")
    require(manifest["official_freeze_hash"] == mapping["official_freeze_hash"] == digest(freeze_bytes)
            and mapping["manifest_sha256"] == digest(manifest_bytes),
            "Manifest, private mapping and formal freeze fingerprints differ.")
    require(mapping["source_hashes"] == sources and mapping["seed"] == settings["case_order_seed"] == freeze["seed"]
            and mapping["reasoning_effort"] == settings["reasoning_effort_requested"] == effort
            and mapping["batch_size"] == settings["batch_size"] == freeze["batch_size"] and settings["tools"] == [],
            "Exchange settings differ from the formal condition.")
    require(type(settings["timeout_seconds"]) is int and settings["timeout_seconds"] > 0,
            "Manifest timeout must be a positive integer.")

    data = load_cases([frozen / path for path in sources])
    if mapping["seed"] is not None:
        random.Random(mapping["seed"]).shuffle(data)
    require(len(data) == manifest["expected_cases"] == count, "Case counts differ.")
    authored = sum(not case["id"].startswith("wdi-") for case in data)
    require(manifest["cohorts"] == {"authored": authored, "wdi": len(data) - authored}, "Cohort counts differ.")
    size = mapping["batch_size"]
    chunks = [data[i:i + size] for i in range(0, len(data), size)]
    require(len(chunks) == len(mapping["batches"]) == len(manifest["batches"]) == manifest["expected_batches"],
            "Manifest or private mapping has a different number of batches.")
    batches = {}
    for i, (chunk, public, private) in enumerate(zip(chunks, manifest["batches"], mapping["batches"]), start=1):
        fields(public, ("batch_id", "prompt_path", "prompt_sha256", "visible_case_ids", "case_positions"),
               "public batch", exact=True)
        fields(private, ("batch_id", "case_ids", "visible_case_ids"), "private batch", exact=True)
        batch_id = f"{i:03d}"
        ids = [case["id"] for case in chunk]
        visible = [f"q{i:02d}" for i in range(1, len(chunk) + 1)]
        require(public["batch_id"] == private["batch_id"] == batch_id and private["case_ids"] == ids
                and public["visible_case_ids"] == private["visible_case_ids"] == visible
                and public["case_positions"] == list(range((i - 1) * size + 1, (i - 1) * size + len(ids) + 1)),
                "Batch mapping differs from the seeded formal order.")
        require(public["prompt_path"] == f"batches/{batch_id}.prompt.txt", "Unexpected public prompt path.")
        prompt = checked_member(exchange, f"{prefix}/{public['prompt_path']}", public["prompt_sha256"])
        expected = (opaque_prompt(prompt_for_batch(chunk, "full", "direct"), ids) if legacy else
                    prompt_for_batch(chunk, view, "direct", opaque_case_ids=True,
                                     verdict_only=verdict_only)).encode("utf-8")
        require(prompt == expected, f"Batch {batch_id} prompt differs from the frozen opaque prompt.")
        if neutral:
            for condition in ("luna-joint-full", "sol62-joint-full"):
                archived = decode_json(member(study, f"{condition}/call-{batch_id}.json"))
                require(archived.get("prompt", "").encode("utf-8") == prompt,
                        f"Batch {batch_id} differs from the archived neutral direct prompt.")
        elif not legacy:
            require(public["prompt_sha256"] == freeze["prompt_sha256"]["joint-full"][i - 1],
                    f"Batch {batch_id} is not the frozen V3 joint prompt.")
        batches[batch_id] = {"cases": chunk, "ids": ids, "visible": visible, "prompt": prompt}

    config = {
        "spec_version": version, "prompt_protocol": PROTOCOL + ("-matched-verdict-v3" if verdict_only else ""),
        "numeric_mode": "direct", "view": view,
        "effort": mapping["reasoning_effort"], "batch_size": size, "case_ids": [x["id"] for x in data],
        "source_hashes": mapping["source_hashes"], "seed": mapping["seed"],
        "expected_batches": len(chunks), "local_output_token_cap": None,
        "timeout_seconds": settings["timeout_seconds"],
    }
    if verdict_only:
        config["score_view"] = "question-only"
    return config, batches, digest(manifest_bytes), evidence_aliases, _map_evidence, parse_answer, score, summarize


def check_match_run(path, config):
    matched = decode_json(member(path, "config.json"))
    for key in ("case_ids", "batch_size", "prompt_protocol", "source_hashes", "effort",
                "view", "numeric_mode", "expected_batches", "seed"):
        require(config[key] == matched.get(key), f"Matched GPT run differs in {key}.")


def load_complete(exchange, prefix, model, run, manifest_hash, version=VERSION):
    raw = member(exchange, f"{prefix}/COMPLETE.json")
    record = fields(decode_json(raw), (
        "spec_version", "manifest_sha256", "model_id", "run_id", "interface", "provider_settings",
        "tool_policy", "attempts",
    ), "completion record")
    no_credentials(record)
    require(record["spec_version"] == version and record["manifest_sha256"] == manifest_hash
            and record["model_id"] == model and record["run_id"] == run,
            "Completion record identity or manifest fingerprint differs.")
    text(record["tool_policy"], "tool policy")
    text(record["interface"], "interface")
    require(isinstance(record["attempts"], list), "Attempt inventory must be an array.")
    return raw, record


def validate_provider_settings(record, model, route):
    settings = fields(record["provider_settings"], (
        "requested_model", "resolved_model", "reasoning_effort", "max_output_tokens",
        "system_instructions", "settings_limitations",
    ), "provider settings")
    limits = settings["settings_limitations"]
    require(isinstance(limits, list) and all(isinstance(x, str) and x.strip() for x in limits),
            "Settings limitations must be an array of nonempty descriptions.")
    resolved = settings["resolved_model"]
    if route == "subagent" and isinstance(resolved, list):
        require(len(resolved) == 1, "Subagent must report one resolved model.")
        resolved = text(resolved[0], "resolved model ID")
    for key in ("requested_model", "resolved_model", "reasoning_effort", "system_instructions"):
        value = resolved if key == "resolved_model" else settings[key]
        if value is None:
            require(bool(limits), f"A reason is required when {key} is unavailable.")
        else:
            text(value, key)
    cap = settings["max_output_tokens"]
    require((type(cap) is int and cap > 0) or (cap is None and limits),
            "Output token cap needs a positive integer or an explicit settings limitation.")
    require(model in (settings["requested_model"], resolved),
            "Delivery model ID matches neither the requested alias nor the resolved model.")


def load_command(exchange, record, supplied, config, batches):
    embedded = record.get("command_id")
    if embedded is not None:
        safe_id(embedded, "embedded command ID")
        require(supplied is None or supplied == embedded, "The supplied and embedded command IDs differ.")
    command_id = safe_id(supplied if supplied is not None else embedded, "authorized command ID")
    raw = member(exchange, f"control/commands/{command_id}.json")
    command = fields(decode_json(raw), ("command_id", "spec_version", "model_id", "view", "batch_ids"),
                     "authorized command")
    require(command["command_id"] == command_id and command["spec_version"] == config.get("spec_version", VERSION)
            and command["model_id"] == record["model_id"] and command["view"] == config["view"],
            "Authorized command does not match the delivery version, model or view.")
    require(command.get("route", "direct") in ("direct", "subagent"), "Unknown authorized command route.")
    if record.get("route") is not None:
        require(record["route"] == command.get("route", "direct"), "Delivery route differs from the command.")
    ids = command["batch_ids"]
    require(isinstance(ids, list) and ids and all(isinstance(x, str) and x in batches for x in ids)
            and len(set(ids)) == len(ids), "Authorized command must contain distinct, known batch IDs.")
    return raw, command


def subagent_trace(records, info, request, response, spec_path, model):
    envelope = fields(records, ("events", "wrapper_instruction"), "subagent transcript")
    text(envelope["wrapper_instruction"], "subagent wrapper")
    require(isinstance(envelope["events"], list), "Subagent transcript must contain ordered events.")
    names, links, sequence = [], [], []
    for event in envelope["events"]:
        fields(event, ("role", "content"), "subagent transcript event")
        blocks = event["content"]
        if not isinstance(blocks, list):
            continue
        for block in blocks:
            require(isinstance(block, dict), "Invalid subagent content block.")
            tag = block.get("type")
            if tag == "tool_use":
                require(event["role"] == "assistant" and event.get("model") == model,
                        "Subagent tool event is not attributed to the declared resolved model.")
                names.append(block.get("name"))
                sequence.append(("use", block))
            elif tag == "tool_result":
                require(event["role"] == "user", "Subagent tool result has an unexpected role.")
                links.append(block.get("tool_use_id"))
                sequence.append(("result", block))

    declared = [item.get("name") if isinstance(item, dict) else item for item in info["tool_calls"]]
    expected = ["Read", "SubagentHandback"]
    require(names == declared and names == expected[:len(names)], "Subagent transcript has unexpected or undeclared tools.")
    if info["status"] != "ok":
        return names
    require(names == expected and [tag for tag, _ in sequence] == ["use", "result", "use", "result"],
            "Successful subagent must show one Read and one handback, each with a result.")
    read, content, handback, confirmation = [block for _, block in sequence]
    read_id, handback_id = text(read.get("id"), "Read tool ID"), text(handback.get("id"), "handback tool ID")
    require(read_id != handback_id and links == [read_id, handback_id]
            and not content.get("is_error") and not confirmation.get("is_error"),
            "Subagent tool results must correspond to their successful calls.")
    require(read.get("input") == {"file_path": str(spec_path)}
            and info.get("model_read_path") == str(spec_path)
            and info.get("model_read_sha256") == digest(request),
            "Subagent Read path or request SHA-256 differs from the authorized prompt.")
    returned = content.get("content")
    require(isinstance(returned, str), "Subagent Read result must contain prompt text.")
    if returned.encode("utf-8") != request:
        source_lines = []
        for number, line in enumerate(returned.splitlines(keepends=True), 1):
            label, separator, payload = line.partition("\t")
            require(separator and label == str(number), "Subagent Read result line numbering is invalid.")
            source_lines.append(payload)
        require("".join(source_lines).encode("utf-8") == request, "Subagent Read result differs from prompt bytes.")
    message = fields(handback.get("input"), ("message",), "SubagentHandback input")["message"]
    require(isinstance(message, str) and message.encode("utf-8") == response,
            "Subagent handback text differs from the delivered raw response.")
    return names


def load_attempts(exchange, prefix, record, batches, authorized, route="direct"):
    attempts = {batch_id: {} for batch_id in batches}
    for item in record["attempts"]:
        fields(item, ("batch_id", "attempt", "status", "request_path", "response_path", "request_sha256",
                      "response_sha256", "error", "tool_calls", "provider_record_path", "provider_record_sha256"),
               "attempt record")
        batch_id, number, status = item["batch_id"], item["attempt"], item["status"]
        require(isinstance(batch_id, str) and batch_id in batches and type(number) is int and number >= 1
                and number not in attempts[batch_id] and status in ("ok", "transport_error"),
                "Unknown batch, invalid attempt sequence, duplicate attempt or invalid status.")
        require(batch_id in authorized, f"Batch {batch_id} is outside the authorized command.")
        if status == "ok":
            require(item["error"] is None, "A successfully returned response cannot carry a transport error.")
        else:
            text(item["error"], "transport error")
        request_path = text(item["request_path"], "request path")
        provider_path = text(item["provider_record_path"], "provider record path")
        request = checked_member(exchange, f"{prefix}/{request_path}", item["request_sha256"])
        require(request == batches[batch_id]["prompt"], f"Batch {batch_id} request bytes differ from the specification.")
        provider = checked_member(exchange, f"{prefix}/{provider_path}", item["provider_record_sha256"])
        events = provider_records(provider)
        provider_texts, detected_tools, capabilities = provider_signals(events)
        response = None
        if item["response_path"] is not None or item["response_sha256"] is not None:
            require(isinstance(item["response_path"], str), "Response path and fingerprint must be given together.")
            response = checked_member(exchange, f"{prefix}/{item['response_path']}", item["response_sha256"])
            no_credentials(response.decode("utf-8"))
        response_matches = None
        if status == "ok":
            require(response is not None, "A successfully returned response must have raw UTF-8 response text.")
            if provider_texts:
                response_matches = response.decode("utf-8") in provider_texts
                require(route == "subagent" or response_matches,
                        "Raw response text differs from the response recorded by the provider.")
        tool_calls = item["tool_calls"]
        require(isinstance(tool_calls, list), "Tool calls must be a list.")
        if route == "subagent":
            trace = subagent_trace(events, item, request, response,
                                   exchange.resolve() / "spec" / record["spec_version"] / "batches" / f"{batch_id}.prompt.txt",
                                   record["model_id"])
            detected_tools.extend(name for name in trace if name not in detected_tools)
            if status == "ok":
                response_matches = True
                provider_texts = [response.decode("utf-8")]
        violation = bool(tool_calls or detected_tools)
        if route == "subagent":
            tool_evidence = "desktop_subagent_route_not_a_closed_tool_run"
        elif violation:
            tool_evidence = "tool_use_observed_or_reported"
        elif not capabilities:
            tool_evidence = "missing_claude_code_init_event"
        elif not all(capabilities):
            tool_evidence = "claude_code_init_has_missing_or_nonempty_capabilities"
        else:
            tool_evidence = "claude_code_init_empty_tools_and_mcp"
        attempts[batch_id][number] = VerifiedAttempt(item, request, response, provider, violation,
                                                      bool(provider_texts), tool_evidence, tuple(detected_tools),
                                                      response_matches)
    for by_attempt in attempts.values():
        require(sorted(by_attempt) == list(range(1, len(by_attempt) + 1)),
                "Batch attempt numbers must be contiguous from one.")
    return attempts


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def score_batch(batch, chosen, config, alias_fn, map_evidence, parse_answer, score):
    info, prompt, raw = chosen.info, chosen.request, chosen.response
    call_id = f"{config['run_id']}-{info['batch_id']}"
    subagent = config["route"] == "subagent"
    response = raw.decode("utf-8") if raw is not None else None
    call = {
        "call_id": call_id, "cases": batch["ids"], "backend": config["backend"],
        "prompt": prompt.decode("utf-8"), "response": response,
        "delivery_attempt": info["attempt"], "provider_record_sha256": info["provider_record_sha256"],
        "provider_response_text_available": chosen.provider_text_present,
        "provider_response_text_matches": chosen.provider_text_matches,
        "closed_tool_policy_verified": chosen.closed_tools_verified,
        "closed_tool_policy_evidence": chosen.closed_tool_evidence,
    }
    if subagent:
        call["subagent_deviations"] = {
            "tool_calls": info["tool_calls"],
            "provider_tool_signals": list(chosen.detected_tools),
            "reported_wrapper": info.get("wrapper"),
        }
    parsed = {}
    if info["status"] == "transport_error":
        call["execution_error"] = info["error"]
    elif chosen.tool_violation and not subagent:
        call["model_violation"] = "Tool use recorded in a closed-evidence delivery."
    else:
        try:
            parsed = parse_answer(response)
            require(isinstance(parsed, dict), "Batch response must be keyed by opaque case ID.")
        except ValueError as exc:
            call["parse_error"] = f"Invalid JSON response ({type(exc).__name__})."
            parsed = {}
    allowed = set(batch["visible"])
    missing, extra = allowed - parsed.keys(), parsed.keys() - allowed
    if (missing or extra) and not any(key in call for key in ("execution_error", "parse_error", "model_violation")):
        call["batch_envelope_error"] = {"missing_visible_case_ids": sorted(missing),
                                        "unexpected_visible_case_ids": sorted(extra)}
    rows = []
    for visible, case in zip(batch["visible"], batch["cases"]):
        omitted = "batch_envelope_error" in call and visible in missing
        if omitted and config.get("spec_version", VERSION) == VERSION:
            continue
        aliases = {alias: item["id"] for alias, item in alias_fn(case).items()}
        answer = map_evidence(parsed.get(visible), aliases)
        row = {
            "id": case["id"], "family": case["family"], "call_id": call_id, "answer": answer,
            "score": score(case, answer, config.get("score_view", "full")),
        }
        for key in ("execution_error", "parse_error", "model_violation"):
            if key in call:
                row[key] = call[key]
        if omitted:
            row["parse_error"] = "The batch response omitted this case."
        rows.append(row)
    return {**call, "rows": rows}


def archive(stage, config, record, complete_bytes, command, command_bytes, attempts, batches, scorers):
    alias_fn, mapping, parser, score, summarize = scorers
    inventory, rows, retries, envelope_errors, retained_errors = {}, [], 0, 0, 0
    successful, verified = [], []
    (stage / "attempts").mkdir()
    for batch_id, by_attempt in attempts.items():
        ordered = [by_attempt[i] for i in sorted(by_attempt)]
        if not ordered:
            continue
        selected = next((entry for entry in ordered if entry.info["status"] == "ok"), ordered[-1])
        returned = selected.info["status"] == "ok"
        if returned:
            successful.append(batch_id)
            if selected.closed_tools_verified:
                verified.append(batch_id)
        inventory[batch_id] = {"selected_attempt": selected.info["attempt"],
                               "selected_status": selected.info["status"],
                               "recorded_attempts": [entry.info["attempt"] for entry in ordered],
                               "closed_tool_policy_evidence": selected.closed_tool_evidence,
                               "attempts_after_first_reply": [
                                   entry.info["attempt"] for entry in ordered
                                   if returned and entry.info["attempt"] > selected.info["attempt"]
                               ]}
        retries += len(ordered) - 1
        retained_errors += sum(entry is not selected and entry.info["status"] == "transport_error"
                               for entry in ordered)
        for entry in ordered:
            prefix = stage / "attempts" / f"{batch_id}-{entry.info['attempt']:03d}"
            prefix.with_suffix(".request.txt").write_bytes(entry.request)
            prefix.with_suffix(".provider.raw").write_bytes(entry.provider)
            if entry.response is not None:
                prefix.with_suffix(".response.txt").write_bytes(entry.response)
        call = score_batch(batches[batch_id], selected, config, alias_fn, mapping, parser, score)
        envelope_errors += int("batch_envelope_error" in call)
        rows.extend(call["rows"])
        write_json(stage / f"call-{batch_id}.json", call)
    summary = summarize(rows, len(config["case_ids"]), config.get("score_view", "full"))
    summary.update(view=config["view"], batch_envelope_errors=envelope_errors,
                   retained_transport_failure_attempts=retained_errors, recorded_retries=retries,
                   attempts_after_first_reply=sum(len(item["attempts_after_first_reply"]) for item in inventory.values()))
    coverage = {
        "authorized_batch_ids": command["batch_ids"],
        "authorized_cases": sum(len(batches[batch_id]["ids"]) for batch_id in command["batch_ids"]),
        "attempted_batch_ids": list(inventory),
        "returned_batch_ids": successful,
        "issued_cases": sum(len(batches[batch_id]["ids"]) for batch_id in inventory),
        "matrix_planned_cases": len(config["case_ids"]),
        "scored_cases": summary["evaluated"],
    }
    summary["command_coverage"] = coverage
    summary["route"] = config["route"]
    summary["formal_pairing_eligible"] = config["formal_pairing_eligible"]
    write_json(stage / "config.json", config)
    write_json(stage / "import-record.json", {
        "spec_version": record["spec_version"], "complete_sha256": digest(complete_bytes), "inventory": inventory,
        "manifest_sha256": record["manifest_sha256"], "provider_settings": record["provider_settings"],
        "interface": record["interface"], "tool_policy": record["tool_policy"],
        "route": config["route"], "formal_pairing_eligible": config["formal_pairing_eligible"],
        "route_deviations": config.get("route_deviations", []),
        "command_id": command["command_id"], "command_sha256": digest(command_bytes),
        "command_coverage": coverage,
        "closed_tool_policy_verified": bool(successful) and successful == verified,
        "closed_tool_policy_evidence": (
            "Desktop Agent subagent route uses inherited instructions and tool-mediated input and return."
            if config["route"] == "subagent" else
            "Every selected successful attempt needs a Claude Code init event with empty tool and MCP "
            "lists and no detected or declared tool use."
        ),
        "closed_tool_policy_verified_successful_batches": verified,
        "selected_successful_batches": successful,
        "selection_rule": "First successfully returned response by attempt number.",
    })
    (stage / "COMPLETE.json").write_bytes(complete_bytes)
    (stage / "COMMAND.json").write_bytes(command_bytes)
    write_json(stage / "summary.json", summary)


def require_no_superseded_reply(parent, command_id, attempts):
    returned = {batch for batch, items in attempts.items() if any(
        entry.info["status"] == "ok" for entry in items.values()
    )}
    if not returned:
        return
    for existing in parent.iterdir():
        if (existing.name.startswith(".") or existing.is_symlink() or not existing.is_dir()
                or not (existing / "import-record.json").is_file()):
            continue
        imported = decode_json(member(existing, "import-record.json"))
        if imported.get("command_id") == command_id:
            seen = imported["command_coverage"]["returned_batch_ids"]
            require(not returned.intersection(seen), "This command already has an accepted reply for an overlapping batch.")


def import_delivery(exchange, study, model, run, output_root, match_run=None, verify_only=False,
                    command_id=None, version=VERSION):
    safe_id(model, "model ID")
    safe_id(run, "run ID")
    config, batches, manifest_hash, *scorers = make_study_context(study, exchange, version)
    if match_run is not None:
        check_match_run(match_run, config)
    prefix = f"deliveries/{version}/{model}/{run}"
    complete_bytes, record = load_complete(exchange, prefix, model, run, manifest_hash, version)
    command_bytes, command = load_command(exchange, record, command_id, config, batches)
    route = command.get("route", "direct")
    validate_provider_settings(record, model, route)
    if route == "direct":
        require(record["tool_policy"] == "disabled", "The delivery must declare tools disabled.")
    attempts = load_attempts(exchange, prefix, record, batches, set(command["batch_ids"]), route)
    planned = sum(len(items) for items in attempts.values())
    require(member(exchange, f"{prefix}/COMPLETE.json") == complete_bytes,
            "The completion record changed during verification.")
    require(member(exchange, f"control/commands/{command['command_id']}.json") == command_bytes,
            "The command record changed during verification.")
    if verify_only:
        return {"verified": True, "imported": False, "attempts": planned, "expected_cases": len(config["case_ids"]),
                "command_id": command["command_id"], "route": route, "authorized_batch_ids": command["batch_ids"],
                "attempted_batch_ids": [key for key, values in attempts.items() if values]}
    config.update(run_id=run, model=model, backend="claude-exchange", workers=None,
                  provider_settings=record["provider_settings"], interface=record["interface"],
                  command_id=command["command_id"], route=route)
    successful = [
        next(entry for _, entry in sorted(items.items()) if entry.info["status"] == "ok")
        for items in attempts.values()
        if any(entry.info["status"] == "ok" for entry in items.values())
    ]
    config["formal_pairing_eligible"] = route == "direct" and bool(successful) and all(
        entry.closed_tools_verified for entry in successful
    )
    if route == "subagent":
        config.update(backend="claude-subagent-deviated", prompt_protocol=f"{config['prompt_protocol']}-subagent-deviated",
                      route_deviations=[
                          "Desktop Agent subagent with inherited system and developer instructions.",
                          "Tool-mediated prompt retrieval and reply return.",
                          "Sampling settings and output limits are not independently verified.",
                      ])
    parent = output_root / version / model
    for directory in (output_root, output_root / version, parent):
        require(not directory.is_symlink(), "The import destination cannot traverse a symbolic link.")
        directory.mkdir(exist_ok=True, parents=True)
    destination = parent / run
    with ExitStack() as stack:
        fd = os.open(parent / ".import-lock", os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        stack.callback(os.close, fd)
        require(stat.S_ISREG(os.fstat(fd).st_mode), "Import lock must be a regular file.")
        fcntl.flock(fd, fcntl.LOCK_EX)
        require(not destination.is_symlink(), "The import destination cannot be a symbolic link.")
        if destination.exists():
            imported = decode_json(member(destination, "import-record.json"))
            require(imported["complete_sha256"] == digest(complete_bytes)
                    and imported["command_sha256"] == digest(command_bytes),
                    "This run ID already contains a different immutable delivery.")
            member(destination, "summary.json")
            return {"verified": True, "imported": False, "already_imported": True,
                    "attempts": planned, "directory": str(destination)}
        require_no_superseded_reply(parent, command["command_id"], attempts)
        stage = Path(mkdtemp(prefix=f".{run}.", dir=parent))
        try:
            archive(stage, config, record, complete_bytes, command, command_bytes, attempts, batches, scorers)
            stage.rename(destination)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    return {"verified": True, "imported": True, "attempts": planned, "directory": str(destination)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exchange", type=Path)
    parser.add_argument("model_id")
    parser.add_argument("run_id")
    parser.add_argument("--study", type=Path, default=PROJECT / "runs/comparison-formal-120")
    parser.add_argument("--spec-version", default=VERSION)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--match-run", type=Path)
    parser.add_argument("--command-id", help="Authorizing command ID, required when absent from COMPLETE.json.")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        output = args.output_root or args.study / "claude-imports"
        result = import_delivery(args.exchange, args.study, args.model_id, args.run_id, output,
                                 args.match_run, args.verify_only, args.command_id, args.spec_version)
    except (OSError, UnicodeError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
