"""Verify and replay archived AI Galaxy completions against an opaque evaluation freeze."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from importlib import import_module
from pathlib import Path
from types import ModuleType
import json
import random
import sys

from import_claude_delivery import checked_member, decode_json, digest, member, require, safe_id
from report_validation_repetition import opaque_prompt
from run_ai_galaxy import BUDGET_LIMIT, MAX_TOKENS, RATES, URL, decode_stream, response_contract, terminal_length_without_text


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_BUDGET_CNY = Decimal(str(BUDGET_LIMIT))
REASONING_EFFORTS = ("low", "none")
LEGACY_REPORT_MODELS = ("qwen3.8-flash", "deepseek-v4.1-flash-1017")
MODULES = ("__main__", "dataset", "formula", "metrics", "models", "transport")
NEUTRAL_SPEC = "scb-v3-neutral-90-opaque-direct"
# Neutral predates code hashes, and Fresh hashes only its three principal Python modules.
# Pin the corresponding V3 replay code recorded by the Challenge and scale-wave freezes.
V3_REPLAY_HASHES = {
    "comparison_bench/__main__.py": "0cbeb567444ee3655e7aff04b3a4b81e8fe7e9b5214a67a6ac19d40548a4f209",
    "comparison_bench/dataset.py": "c4785b59477eb44fb46cc7e954617efc4939cfdddcbba2d1e8d059b11f2016d1",
    "comparison_bench/formula.py": "96f9cea26028bfd0a2266c37634cb56feedc469a722939a7ebe9e00fe8b46100",
    "comparison_bench/metrics.py": "3d07482d570dbb5c694c979b4f618d00d47da7b1db609fe30bbe5319ecc98930",
    "comparison_bench/models.py": "9949fa1f72487383f3e4d982c0dad2cbf0726ea689b2bae08dc5596925070359",
    "comparison_bench/transport.py": "f396d9e1df44675e53aab72feaa8632a708a746f883f5ed6c8aa1d75760d8d81",
}


def json_artifact(root, path):
    data = member(root, path)
    value = decode_json(data)
    require(isinstance(value, dict), f"{path} must contain a JSON object.")
    return data, value


def optional_artifact(root, path):
    try:
        return member(root, path)
    except FileNotFoundError:
        return None


def scorer(code, hashes, freeze_sha):
    for name in MODULES:
        path = f"comparison_bench/{name}.py"
        require(path in hashes, f"The freeze lacks a replay code hash for {path}.")
    for path, expected in hashes.items():
        checked_member(code, path, expected)

    name = f"_ai_galaxy_frozen_{freeze_sha}"
    package = ModuleType(name)
    package.__path__ = [str(code / "comparison_bench")]
    package.__package__ = name
    sys.modules.setdefault(name, package)
    dataset = import_module(f"{name}.dataset")
    main = import_module(f"{name}.__main__")
    transport = import_module(f"{name}.transport")
    metrics = import_module(f"{name}.metrics")
    return dataset, main._map_evidence, transport.parse_answer, metrics.score


def load_spec(spec, study, code_override=None):
    manifest_bytes, manifest = json_artifact(spec, "manifest.json")
    version = safe_id(manifest["spec_version"], "spec version")
    manifest_sha = digest(manifest_bytes)
    neutral = version == NEUTRAL_SPEC
    freeze_bytes, freeze = json_artifact(study, "neutral-rewrite-freeze.json" if neutral else "freeze.json")
    freeze_sha = digest(freeze_bytes)
    _, mapping = json_artifact(study, f"exchange-mappings/{version}.json")
    require(manifest["view"] == "full" and manifest["numeric_mode"] == "direct",
            "Only the sealed full-evidence, direct-response condition can be replayed.")
    require(manifest["official_freeze_hash"] == mapping["official_freeze_hash"] == freeze_sha
            and mapping["manifest_sha256"] == manifest_sha and mapping["spec_version"] == version,
            "The public manifest, private mapping, and dataset freeze fingerprints differ.")

    legacy = "data_sha256" in freeze
    if legacy:
        code = code_override or study / "frozen-code"
        corpus = study / "frozen-code"
        sources = freeze["data_sha256"]
        code_hashes = freeze["scoring_and_runner_sha256"]
        expected_count = freeze["case_count"]
        effort = freeze["reasoning_effort"]
    else:
        code = code_override or PROJECT
        corpus = PROJECT
        sources = freeze["files"]
        code_hashes = {**V3_REPLAY_HASHES, **freeze.get("runner_sha256", {})}
        expected_count = freeze["evaluated_cases"] if neutral else freeze["count"]
        effort = freeze["effort"]
    for path, expected in sources.items():
        checked_member(corpus, path, expected)
    dataset, map_evidence, parse_answer, score = scorer(code, code_hashes, freeze_sha)
    case_region = {}
    cases = []
    for source in sources:
        source_cases = dataset.load_cases([corpus / source])
        stem = Path(source).stem
        for case in source_cases:
            case_region[case["id"]] = stem.removeprefix("challenge_").removeprefix("fresh_") if stem != "evaluation-order" else None
        cases.extend(source_cases)
    by_id = {case["id"]: case for case in cases}
    require(len(cases) == len(by_id) == expected_count == manifest["expected_cases"],
            "The frozen case count or case IDs differ.")
    settings = manifest["model_settings"]
    size = freeze["batch_size"]
    seed = freeze["seed"]
    require(mapping["source_hashes"] == sources and type(size) is int and size > 0
            and size == mapping["batch_size"] == settings["batch_size"]
            and seed == mapping["seed"] == settings["case_order_seed"]
            and effort == mapping["reasoning_effort"] == settings["reasoning_effort_requested"]
            and settings["tools"] == [], "The manifest settings differ from the authenticated freeze.")

    if seed is not None:
        random.Random(seed).shuffle(cases)
    if "case_ids_in_prompt_order" in freeze:
        require(freeze["case_ids_in_prompt_order"] == [case["id"] for case in cases],
                "The frozen case order differs from the selected corpus.")
    if neutral:
        for condition in ("luna-joint-full", "sol62-joint-full"):
            _, archived = json_artifact(study, f"{condition}/config.json")
            expected = {"case_ids": [case["id"] for case in cases], "source_hashes": sources,
                        "seed": seed, "batch_size": size, "view": "full", "numeric_mode": "direct",
                        "prompt_protocol": "measurements-v4-opaque-ids", "effort": effort,
                        "timeout_seconds": settings["timeout_seconds"]}
            require(all(archived.get(key) == value for key, value in expected.items()),
                    f"The archived neutral direct condition differs for {condition}.")
    for case in cases:
        if case_region[case["id"]] is None:
            # Interleaved scale waves retain the source region in the case IDs.
            parts = case["id"].split("-")
            region = next((part for part in parts[:3] if part in {"eu", "int", "na"}), None)
            case_region[case["id"]] = (
                {"eu": "europe", "int": "international", "na": "north_america"}.get(region)
                or "combined"
            )
    wdi = sum(case["id"].startswith("wdi-") for case in cases)
    require(manifest["cohorts"] == {"authored": len(cases) - wdi, "wdi": wdi},
            "Public cohort totals differ from the frozen cases.")
    chunks = [cases[offset:offset + size] for offset in range(0, len(cases), size)]
    require(len(chunks) == manifest["expected_batches"] == len(manifest["batches"]) == len(mapping["batches"]),
            "The manifest and private batch counts differ.")
    batches = {}
    for i, (chunk, public, private) in enumerate(zip(chunks, manifest["batches"], mapping["batches"]), start=1):
        batch_id = f"{i:03d}"
        visible = [f"q{slot:02d}" for slot in range(1, len(chunk) + 1)]
        ids = [case["id"] for case in chunk]
        start = (i - 1) * size + 1
        require(public["batch_id"] == private["batch_id"] == batch_id
                and public["visible_case_ids"] == private["visible_case_ids"] == visible
                and private["case_ids"] == ids
                and public["case_positions"] == list(range(start, start + len(chunk))),
                f"Batch {batch_id} differs from the authenticated case ordering.")
        path = f"batches/{batch_id}.prompt.txt"
        require(public["prompt_path"] == path, f"Unexpected prompt artifact for batch {batch_id}.")
        prompt = checked_member(spec, path, public["prompt_sha256"])
        if legacy:
            expected = opaque_prompt(dataset.prompt_for_batch(chunk, "full", "direct"), ids)
        else:
            expected = dataset.prompt_for_batch(chunk, "full", "direct", opaque_case_ids=True)
            if neutral:
                for condition in ("luna-joint-full", "sol62-joint-full"):
                    _, archived = json_artifact(study, f"{condition}/call-{batch_id}.json")
                    require(archived.get("prompt") == expected and archived.get("cases") == ids,
                            f"Batch {batch_id} differs from the archived neutral direct prompt.")
            else:
                require(digest(prompt) == freeze["prompt_sha256"]["joint-full"][i - 1],
                        f"Batch {batch_id} differs from the V3 joint-full prompt hash.")
        require(prompt == expected.encode("utf-8"), f"Batch {batch_id} differs from the frozen prompt rendering.")
        batches[batch_id] = (chunk, visible, prompt)
    return manifest, manifest_sha, freeze_sha, batches, case_region, dataset.evidence_aliases, map_evidence, parse_answer, score


def archive_batch(run, model_root, model, batch_id, batch, manifest, manifest_sha, parse_answer, max_tokens, stream,
                  reasoning_effort=None):
    cases, visible, prompt = batch
    shape = manifest.get("response_shape")
    response_keys = set(visible)
    if shape is not None:
        named = [item for item in manifest["batches"] if item["batch_id"] == batch_id]
        require(len(named) == 1 and not visible and len(cases) == 1,
                f"{batch_id}: inconsistent singleton verdict layout.")
        response_keys, _ = response_contract(manifest, named[0])
    require(reasoning_effort is None or (reasoning_effort in REASONING_EFFORTS and model.startswith("deepseek-")),
            "Explicit reasoning effort requires a supported DeepSeek request.")
    requested_reasoning = reasoning_effort or "gateway_default"
    archive = {"id": batch_id, "case_count": len(cases), "prompt_sha256": digest(prompt),
               "reasoning_effort_requested": requested_reasoning, "reasoning_effort_effective": None}
    directory = model_root / batch_id
    if not directory.exists():
        return dict(archive, state="unsubmitted"), None
    relative = directory.relative_to(run)
    request_bytes, request = json_artifact(run, str(relative / "request.json"))
    expected_request = {"model": model, "max_tokens": max_tokens,
                        "messages": [{"role": "user", "content": prompt.decode("utf-8")}]}
    if reasoning_effort is not None:
        expected_request["reasoning_effort"] = reasoning_effort
    if stream:
        expected_request.update(stream=True, stream_options={"include_usage": True})
    require(request == expected_request and type(request["max_tokens"]) is int,
            f"{model} batch {batch_id} request differs from the authorized frozen text or payload.")
    archive["request_sha256"] = digest(request_bytes)
    status_bytes = optional_artifact(run, str(relative / "status.json"))
    if status_bytes is None:
        return dict(archive, state="pending"), None
    status = decode_json(status_bytes)
    require(isinstance(status, dict), f"{model} batch {batch_id} status is invalid.")
    expected = {"spec_version": manifest["spec_version"], "spec_sha256": manifest_sha,
                "batch_id": batch_id, "prompt_sha256": digest(prompt), "request_model": model,
                "request_max_tokens": max_tokens, "api_endpoint": URL, "requested_reasoning": requested_reasoning,
                "requested_tool_configuration": [], "view": manifest["view"], "numeric_mode": "direct"}
    if shape is not None:
        expected["response_shape"] = shape
    require(all(status.get(key) == value for key, value in expected.items()) and status.get("stream", False) is stream,
            f"{model} batch {batch_id} status metadata differs from the authorized request.")
    archive.update(status_sha256=digest(status_bytes), http_status=status.get("http_status"),
                   elapsed_seconds=status.get("elapsed_seconds"), proxy_route=status.get("proxy_route"),
                   conservative_budget_reservation_cny=status.get("conservative_budget_reservation_cny"))

    raw_sse = optional_artifact(run, str(relative / "provider-response.sse"))
    raw_json = optional_artifact(run, str(relative / "provider-response.json"))
    require(raw_sse is None or (stream and raw_json is None),
            f"{model} batch {batch_id} has inconsistent raw response types.")
    raw_provider = raw_sse if raw_sse is not None else raw_json
    capture = status.get("provider_body_capture")
    if capture is not None:
        require(capture in ("archived", "empty", "withheld") and (capture == "archived") == bool(raw_provider),
                f"{model} batch {batch_id} capture status differs from the raw provider response.")
        archive["provider_body_capture"] = capture
    if raw_provider is not None:
        archive["provider_response_sha256"] = digest(raw_provider)
        archive["provider_response_bytes"] = len(raw_provider)
    if status.get("transport_error"):
        return dict(archive, state="transport_failure", error_type=status["transport_error"]), None
    require(type(status.get("http_status")) is int and 200 <= status["http_status"] < 300,
            f"{model} batch {batch_id} is marked as successful without HTTP success.")
    raw_response = optional_artifact(run, str(relative / "response.txt"))
    try:
        if raw_sse is not None:
            provider = decode_stream(raw_sse, allow_empty_length=status.get("finish_reason") == "length")
            _, decoded = json_artifact(run, str(relative / "decoded-response.json"))
            require(provider == decoded, "Decoded stream differs from the raw event archive.")
        else:
            provider = decode_json(raw_provider) if raw_provider is not None else None
        choice, = provider["choices"]
        message = choice["message"]
        response = message["content"]
        require(isinstance(response, str), "Provider content is not text.")
    except (KeyError, TypeError, ValueError, AttributeError):
        require(raw_response is None and status.get("parse_error"),
                f"{model} batch {batch_id} has inconsistent provider content and status.")
        if raw_sse is not None and status.get("parse_error") == "ValueError" and "usage" not in status:
            try:
                limit_reply = terminal_length_without_text(raw_sse, model)
            except (ValueError, KeyError, TypeError, AttributeError):
                pass
            else:
                return dict(archive, state="provider_failure", error_type="output_limit_before_assistant_text",
                            returned_model=model, finish_reason="length", response_encoding="sse",
                            usage=limit_reply["usage"], usage_source="raw_sse"), None
        return dict(archive, state="provider_failure", error_type="invalid_provider_body"), None

    require(response.encode("utf-8") == raw_response,
            f"{model} batch {batch_id} assistant text differs from the raw provider response.")
    require(status.get("usage") == (provider.get("usage") or {})
            and status.get("returned_model") == provider.get("model")
            and status.get("provider_id") == provider.get("id")
            and status.get("finish_reason") == choice.get("finish_reason")
            and status.get("observed_tool_calls") is bool(message.get("tool_calls")),
            f"{model} batch {batch_id} provider metadata differs from the raw response.")
    usage = provider.get("usage") or {}
    require(isinstance(usage, dict), f"{model} batch {batch_id} has malformed token metadata.")
    completion = usage.get("completion_tokens")
    archive.update(response_sha256=digest(raw_response), returned_model=provider.get("model"),
                   response_encoding="sse" if raw_sse is not None else "json",
                   nonempty_assistant_text=bool(response.strip()),
                   finish_reason=choice.get("finish_reason"), usage=usage,
                   completion_tokens_above_requested_cap=completion > max_tokens
                   if type(completion) is int and completion >= 0 else None)
    if message.get("tool_calls") or message.get("function_call") or choice.get("finish_reason") in {"tool_calls", "function_call"}:
        return dict(archive, state="tool_policy_violation"), None
    if not response and choice.get("finish_reason") == "length" and raw_sse is not None:
        require(status.get("parse_error") and not status.get("parsed_cases"),
                f"{model} batch {batch_id} recorded cases despite no assistant text.")
        return dict(archive, state="provider_failure", error_type="output_limit_before_assistant_text"), None

    try:
        answer = parse_answer(response)
    except (ValueError, RecursionError):
        require(status.get("parse_error"), f"{model} batch {batch_id} parsing disagrees with the runner record.")
        return dict(archive, state="parse_failure"), None
    if not isinstance(answer, dict) or set(answer) != response_keys:
        require(status.get("parse_error"), f"{model} batch {batch_id} envelope disagrees with the runner record.")
        actual = set(answer) if isinstance(answer, dict) else set()
        if shape is not None:
            return dict(archive, state="envelope_failure", missing_response_keys=sorted(response_keys - actual),
                        unexpected_response_key_count=len(actual - response_keys)), None
        return dict(archive, state="envelope_failure", missing_visible_ids=sorted(response_keys - actual),
                    unexpected_id_count=len(actual - response_keys)), None
    require(status.get("parse_error") is None and status.get("parsed_cases") == len(cases),
            f"{model} batch {batch_id} exact-ID parsing disagrees with the runner record.")
    return dict(archive, state="evaluated"), answer


def summarize(rows):
    states = Counter(row["state"] for row in rows)
    evaluated = [row["score"] for row in rows if row["state"] == "evaluated"]
    component_totals = defaultdict(Counter)
    for grade in evaluated:
        for name, passed in grade["checks"].items():
            component_totals[name].update(tested=1, passed=int(passed))
    components = {name: {"tested": component_totals[name]["tested"],
                         "passed": component_totals[name]["passed"]}
                  for name in ("format", "verdict", "repair", "evidence_coverage", "evidence_precision", "numeric_result")}
    checks = components["format"]
    return {"planned": len(rows), "submitted": len(rows) - states["unsubmitted"],
            "terminal": len(rows) - states["unsubmitted"] - states["pending"],
            "returned": sum("response_sha256" in row for row in rows), "parsed_exact_ids": len(evaluated),
            "evaluated": len(evaluated), "format_correct": checks["passed"],
            "format_failures": checks["tested"] - checks["passed"],
            "strict": sum(grade["strict_pass"] for grade in evaluated),
            "verdict_and_repair": sum(grade["verdict_and_repair"] for grade in evaluated),
            "by_state": dict(sorted(states.items())), "component_counts": components}


def cost_record(model, batches):
    prompt_rate, completion_rate = map(lambda n: Decimal(str(n)), RATES[model])
    token_fields = ("prompt_tokens", "completion_tokens", "total_tokens")
    summed = Counter()
    covered = unknown = 0
    amount = Decimal(0)
    reservations = []
    for archive in batches:
        if archive["state"] == "unsubmitted":
            continue
        reserved = archive.get("conservative_budget_reservation_cny")
        if type(reserved) in (int, float) and reserved >= 0:
            reservations.append(Decimal(str(reserved)))
        usage = archive.get("usage", {})
        observed = {name: usage[name] for name in token_fields
                    if type(usage.get(name)) is int and usage[name] >= 0}
        summed.update(observed)
        for parent, child, name in (("prompt_tokens_details", "cached_tokens", "cached_prompt_tokens"),
                                    ("completion_tokens_details", "reasoning_tokens", "reasoning_tokens")):
            detail = usage.get(parent)
            value = detail.get(child) if isinstance(detail, dict) else None
            if type(value) is int and value >= 0:
                summed[name] += value
        if not {"prompt_tokens", "completion_tokens"} <= observed.keys():
            unknown += 1
            continue
        covered += 1
        amount += (observed["prompt_tokens"] * prompt_rate + observed["completion_tokens"] * completion_rate) / 1_000_000
    return {"rate_cny_per_million": {"prompt": str(prompt_rate), "completion": str(completion_rate)},
            "usage_reported": covered, "billing_unknown": unknown, "tokens_observed": dict(summed),
            "archived_reservations_reported": len(reservations),
            "estimated_archived_reservations_cny": str(sum(reservations, Decimal(0))) if reservations else None,
            "estimated_reported_usage_cny": str(amount) if covered else None}


def attempt_path(path):
    require(isinstance(path, str), "An attempt subdirectory must be a relative path.")
    return "/".join(safe_id(part, "attempt directory component") for part in path.split("/"))


def evaluate(spec, study, run, models, batch_ids=None, code_override=None, budget_cny=DEFAULT_BUDGET_CNY,
             include_rows=False, max_tokens=MAX_TOKENS, stream=False, attempt_subdir=None, retries=(),
             reasoning_effort=None):
    manifest, manifest_sha, freeze_sha, batches, regions, aliases, map_evidence, parse_answer, score = load_spec(
        spec, study, code_override)
    selected = list(batches) if batch_ids is None else batch_ids
    require(bool(selected) and len(selected) == len(set(selected)) and set(selected) <= batches.keys(),
            "Choose distinct batch IDs from the authenticated manifest.")
    attempt_roots = ([attempt_path(attempt_subdir)] if attempt_subdir else [None])
    attempt_roots.extend(attempt_path(name) for name in retries)
    require(len(attempt_roots) == len(set(attempt_roots)), "Choose distinct attempt directories.")
    output = {"spec_version": manifest["spec_version"], "manifest_sha256": manifest_sha,
              "official_freeze_sha256": freeze_sha, "interface": "AI Galaxy Chat Completions",
              "prompt_provenance": "neutral rewrite freeze and two matching GPT prompt archives"
              if manifest["spec_version"] == NEUTRAL_SPEC else "frozen study prompt validation",
              "scorer_provenance": "hash-checked shared V3 replay code"
              if manifest["spec_version"] == NEUTRAL_SPEC else "hash-checked study replay code",
              "view": "full", "numeric_mode": "direct", "manifest_cases": manifest["expected_cases"],
              "manifest_batches": manifest["expected_batches"], "planned_batch_ids": selected,
              "provider_conditions": {"endpoint": URL, "reasoning": reasoning_effort or "gateway_default",
                                      "reasoning_effort_effective": None,
                                      "stream_requested": stream, "max_output_tokens_requested": max_tokens,
                                      "tools_requested": [], "tool_observation": "returned model tool-call signals",
                                      "prompt_format": "single user message", "attempt_subdirectories": attempt_roots},
              "runs": {}}
    for model in models:
        rows = []
        archives = []
        attempts = []
        model_dir = run / model
        for batch_id in selected:
            batch = batches[batch_id]
            cases, visible, _ = batch
            archive, answer = None, None
            for root in attempt_roots:
                folder = model_dir / root if root else model_dir
                trial, trial_answer = archive_batch(
                    run, folder, model, batch_id, batch, manifest, manifest_sha, parse_answer, max_tokens, stream,
                    reasoning_effort)
                if archive is not None and trial["state"] == "unsubmitted":
                    continue
                require(archive is None or archive["state"] == "transport_failure",
                        f"{model} batch {batch_id} has a retry after an unresolved or returned attempt.")
                archive, answer = dict(trial, attempt_subdirectory=root), trial_answer
                if trial["state"] != "unsubmitted":
                    attempts.append(archive)
            archives.append(archive)
            for case, case_key in zip(cases, visible):
                row = {"id": case["id"], "state": archive["state"], "batch_id": batch_id,
                       "family": case["family"], "region": regions[case["id"]],
                       "cohort": "wdi" if case["id"].startswith("wdi-") else "authored",
                       "gold_verdict": case["gold"]["verdict"],
                       "numeric": ("no_target" if case.get("numeric_target") is None
                                   else "calculable" if case["gold"].get("numeric_result") is not None else "null")}
                if "response_sha256" in archive:
                    row["response_sha256"] = archive["response_sha256"]
                if answer is not None:
                    canonical = {alias: excerpt["id"] for alias, excerpt in aliases(case).items()}
                    row["score"] = score(case, map_evidence(answer[case_key], canonical), "full")
                rows.append(row)
        strata = {}
        for dimension in ("cohort", "region", "family", "gold_verdict", "numeric"):
            groups = defaultdict(list)
            for row in rows:
                groups[row[dimension]].append(row)
            strata[dimension] = {name: summarize(group) for name, group in sorted(groups.items())}
        report = {"requested_model": model,
                  "returned_models": sorted({batch["returned_model"] for batch in archives
                                              if isinstance(batch.get("returned_model"), str)}),
                  "batches": archives, "batch_states": dict(Counter(batch["state"] for batch in archives)),
                  "attempts": attempts, "attempt_states": dict(Counter(batch["state"] for batch in attempts)),
                  "attempts_with_completion_tokens_above_requested_cap": [
                      {"batch_id": batch["id"], "attempt_subdirectory": batch["attempt_subdirectory"],
                       "completion_tokens": batch["usage"]["completion_tokens"]}
                      for batch in attempts if batch.get("completion_tokens_above_requested_cap")
                  ],
                  "counts": summarize(rows), "strata": strata, "usage": cost_record(model, attempts)}
        if include_rows:
            report["rows"] = rows
        output["runs"][model] = report

    costs = [report["usage"]["estimated_reported_usage_cny"] for report in output["runs"].values()]
    amount = sum((Decimal(cost) for cost in costs if cost is not None), Decimal(0))
    unknown = sum(report["usage"]["billing_unknown"] for report in output["runs"].values())
    output["budget"] = {
        "cap_cny": str(budget_cny) if budget_cny is not None else None,
        "estimated_reported_usage_cny": str(amount) if any(cost is not None for cost in costs) else None,
        "submitted_batches_without_complete_billing_telemetry": unknown,
        "observed_usage_exceeds_cap": amount > budget_cny
        if budget_cny is not None and any(cost is not None for cost in costs) else None,
        "final_cost": "unverified",
    }
    return output


def positive_decimal(value):
    try:
        amount = Decimal(value)
    except InvalidOperation:
        amount = Decimal("NaN")
    if not amount.is_finite() or amount <= 0:
        raise argparse.ArgumentTypeError("Specify a finite positive CNY amount.")
    return amount


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--models", choices=RATES, nargs="+", default=list(LEGACY_REPORT_MODELS))
    parser.add_argument("--batches", nargs="+", help="Report this explicitly selected plan instead of the full manifest.")
    parser.add_argument("--attempt-subdir", help="Use this per-model archive subdirectory as the first attempt.")
    parser.add_argument("--retry", action="append", default=[], help="Include this per-model transport retry subdirectory in order.")
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS, help="Expected output cap for this entire replay condition.")
    parser.add_argument("--reasoning-effort", choices=REASONING_EFFORTS,
                        help="Verify this explicit DeepSeek request setting. Default is gateway-default.")
    parser.add_argument("--stream", action="store_true", help="Verify the streaming request profile.")
    parser.add_argument("--frozen-code", type=Path, help="Optional code root. All source hashes must match the freeze.")
    parser.add_argument("--budget-cny", type=positive_decimal, default=DEFAULT_BUDGET_CNY)
    parser.add_argument("--output", type=Path, help="Write a new report file. Defaults to stdout.")
    parser.add_argument("--rows", action="store_true", help="Include private per-case scores in the report.")
    args = parser.parse_args(argv)
    sys.dont_write_bytecode = True
    try:
        require(len(set(args.models)) == len(args.models), "Choose distinct model IDs.")
        require(1 <= args.max_tokens <= 16384, "Expected output cap must be 1 through 16384 tokens.")
        report = evaluate(args.spec.resolve(), args.study.resolve(), args.run.resolve(), args.models,
                          args.batches, args.frozen_code.resolve() if args.frozen_code else None,
                          args.budget_cny, args.rows, args.max_tokens, args.stream, args.attempt_subdir, args.retry,
                          args.reasoning_effort)
        rendered = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.output:
            with args.output.open("x", encoding="utf-8") as handle:
                handle.write(rendered)
        else:
            print(rendered, end="")
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
