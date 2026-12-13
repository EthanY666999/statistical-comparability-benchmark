"""Reconcile the local gateway reservation ledger with archived status metadata."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import re

from import_claude_delivery import decode_json, member
from report_ai_galaxy import cost_record
from run_ai_galaxy import BUDGET_LIMIT, BUDGET_LOG, RATES, URL, terminal_length_without_text


PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = Path("runs/comparison-v3-preparation/gateway-budget-live.json")
BUFFER_CNY = Decimal("0.25")
COMPONENT = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*")
TOKEN_KEYS = ("prompt_tokens", "completion_tokens")


def request_relative(project, raw):
    if not isinstance(raw, str):
        raise ValueError("request path must be a string")
    path = Path(raw)
    if not path.is_absolute() or str(path) != raw:
        raise ValueError("request path must be canonical")
    try:
        relative = path.relative_to(project / "runs")
    except ValueError:
        raise ValueError("request path must be under this project's runs directory") from None
    if (relative.name != "request.json" or len(relative.parts) < 3
            or any(COMPONENT.fullmatch(part) is None for part in relative.parts)):
        raise ValueError("request path has an invalid archive layout")
    if path.resolve() != path:
        raise ValueError("request path must not traverse symlinks")
    return relative


def ledger_snapshot(project):
    path = project / BUDGET_LOG
    if path.resolve() != path or not path.is_file():
        raise ValueError("The exact shared budget ledger must be a regular project file.")
    with path.open("rb") as stream:
        fcntl.flock(stream, fcntl.LOCK_SH)
        raw = stream.read()
        snapshot_utc = datetime.now(timezone.utc).isoformat()
    records, seen = [], set()
    for number, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            data = decode_json(line)
            if not isinstance(data, dict) or not isinstance(data.get("model"), str) or data["model"] not in RATES:
                raise ValueError("unknown authorized model")
            path = request_relative(project, data.get("request"))
            value = data.get("reserved_cny")
            if type(value) not in (int, float) or not 0 < value <= BUDGET_LIMIT:
                raise ValueError("invalid reservation amount")
            if path in seen:
                raise ValueError("duplicate request reservation")
        except (ValueError, OSError, RuntimeError) as error:
            reason = str(error) if type(error) is ValueError and not isinstance(error, UnicodeError) else None
            raise ValueError(f"Budget ledger line {number}: {reason or 'invalid reservation record'}.") from None
        seen.add(path)
        records.append((path, data["model"], value))
    return records, {"sha256": sha256(raw).hexdigest(), "snapshot_utc": snapshot_utc, "reservations": len(records)}


def nonnegative_int(value):
    return type(value) is int and value >= 0


def classify_attempt(project, relative, model, reserved):
    """Match the ledger to status, recovering usage from a verifiable length-limited raw stream if needed."""
    request = project / "runs" / relative
    if request.resolve() != request or (request.exists() and not request.is_file()):
        return {"state": "invalid_request_archive", "usage": {}}
    request_present = request.is_file()
    try:
        data = decode_json(member(project / "runs", relative.with_name("status.json").as_posix()))
    except FileNotFoundError:
        state = "request_without_status" if request_present else "missing_request_and_status"
        return {"state": state, "usage": {}}
    except (OSError, ValueError):
        return {"state": "unreadable_or_incomplete_status", "usage": {}}

    if not request_present:
        return {"state": "missing_request_with_status", "usage": {}}
    if not isinstance(data, dict) or data.get("request_model") != model or data.get("api_endpoint") != URL:
        return {"state": "status_identity_mismatch", "usage": {}}
    if data.get("conservative_budget_reservation_cny") != reserved:
        return {"state": "status_reservation_mismatch", "usage": {}}
    if not data.get("finished_utc"):
        return {"state": "nonterminal_status", "usage": {}}
    if data.get("transport_error"):
        state = "transport_failed"
    elif data.get("observed_tool_calls"):
        state = "tool_policy_failed"
    elif data.get("parse_error"):
        state = "reply_parse_failed"
    else:
        state = "terminal_ok"

    usage = data.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    if (not usage and state == "reply_parse_failed" and data.get("stream") is True
            and type(data.get("http_status")) is int and 200 <= data["http_status"] < 300
            and data.get("provider_body_capture") == "archived"):
        try:
            raw = member(project / "runs", relative.with_name("provider-response.sse").as_posix())
            recovered = terminal_length_without_text(raw, model)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
        else:
            usage = recovered["usage"]
            state = "output_limit_before_assistant_text"
    cap = data.get("request_max_tokens")
    completion = usage.get("completion_tokens")
    return {"state": state, "usage": usage, "terminal": True,
            "completion_tokens_above_requested_cap": nonnegative_int(cap) and cap > 0
            and nonnegative_int(completion) and completion > cap,
            "requested_cap": cap if nonnegative_int(cap) else None}


def group_summary(attempts):
    by_model = defaultdict(list)
    for attempt in attempts:
        by_model[attempt["model"]].append(attempt)
    costs = {model: cost_record(model, items) for model, items in by_model.items()}
    states = Counter(item["state"] for item in attempts)
    tokens, prices = Counter(), []
    for cost in costs.values():
        tokens.update(cost["tokens_observed"])
        if cost["estimated_reported_usage_cny"] is not None:
            prices.append(Decimal(cost["estimated_reported_usage_cny"]))
    usage_known = sum(cost["usage_reported"] for cost in costs.values())
    return {
        "reservations": len(attempts),
        "estimated_reserved_cny_before_shared_buffer": str(sum(
            (Decimal(str(item["conservative_budget_reservation_cny"])) for item in attempts), Decimal(0))),
        "calls_by_archive_state": dict(sorted(states.items())),
        "terminal_calls": sum(bool(item.get("terminal")) for item in attempts),
        "failed_terminal_calls": sum(states[state] for state in (
            "transport_failed", "tool_policy_failed", "reply_parse_failed", "output_limit_before_assistant_text")),
        "no_status_archive": states["request_without_status"] + states["missing_request_and_status"],
        "request_archive_missing": states["missing_request_and_status"] + states["missing_request_with_status"],
        "pending_or_interrupted": sum(states[state] for state in (
            "request_without_status", "missing_request_and_status", "unreadable_or_incomplete_status", "nonterminal_status")),
        "usage_known": usage_known, "usage_unknown": len(attempts) - usage_known,
        "terminal_usage_unknown": sum(bool(item.get("terminal")) and not all(
            nonnegative_int(item["usage"].get(key)) for key in TOKEN_KEYS) for item in attempts),
        "tokens_observed": dict(tokens),
        "high_card_estimated_observed_usage_cny": str(sum(prices, Decimal(0))) if prices else None,
        "provider_reported_over_cap_calls": sum(bool(item.get("completion_tokens_above_requested_cap"))
                                               for item in attempts),
    }


def report(project):
    project = project.resolve()
    rows, snapshot = ledger_snapshot(project)
    attempts, models, prefixes = [], defaultdict(list), defaultdict(list)
    for relative, model, reserved in rows:
        attempt = {"model": model, "conservative_budget_reservation_cny": reserved,
                   "archive_attempt": (Path("runs") / relative.parent).as_posix(),
                   **classify_attempt(project, relative, model, reserved)}
        attempts.append(attempt)
        models[model].append(attempt)
        prefixes[(Path("runs") / relative.parts[0]).as_posix()].append(attempt)
    total = group_summary(attempts)
    limit = Decimal(str(BUDGET_LIMIT))
    committed = Decimal(total["estimated_reserved_cny_before_shared_buffer"]) + BUFFER_CNY
    return {
        "ledger": {"path": BUDGET_LOG.as_posix(), **snapshot},
        "authorized_total": {**total, "shared_buffer_cny": str(BUFFER_CNY),
                             "estimated_reserved_cny_with_shared_buffer": str(committed),
                             "conservative_budget_limit_cny": str(limit),
                             "remaining_conservative_budget_cny": str(limit - committed)},
        "authorized_by_model": {model: group_summary(models[model]) for model in sorted(RATES)},
        "by_intended_artifact_prefix": {prefix: group_summary(items) for prefix, items in sorted(prefixes.items())},
        "rate_cny_per_million_tokens": {
            model: {"prompt": str(prompt), "completion": str(completion)}
            for model, (prompt, completion) in sorted(RATES.items())},
        "provider_reported_over_cap": [
            {"model": item["model"], "archive_attempt": item["archive_attempt"],
             "requested_max_tokens": item["requested_cap"], "completion_tokens": item["usage"]["completion_tokens"]}
            for item in attempts if item.get("completion_tokens_above_requested_cap")],
        "actual_provider_settlement_cny": None,
        "interpretation": {
            "ledger_scope": "Reservations under the shared ledger, even where a request never reached the provider.",
            "archive_snapshot": "The ledger is locked while copied. Status files may finish after this snapshot.",
            "pending_or_interrupted": "Incomplete or absent archives cannot establish live work or provider billing.",
            "price": "List-rate estimate on complete prompt and completion usage. No extra charge is imputed for "
                     "reasoning within completion tokens. Actual settlement and cache discounts are unavailable.",
            "provenance": "Billing telemetry from local status files, with a finished raw event stream used when the "
                          "runner could not record usage for an output-limit stop before assistant text.",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help=f"Save a JSON snapshot to {OUTPUT}.")
    args = parser.parse_args()
    try:
        result = report(PROJECT)
        rendered = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
        if args.output:
            expected = PROJECT / OUTPUT
            if args.output.resolve() != expected or expected.resolve() != expected:
                raise ValueError(f"The optional snapshot destination is {OUTPUT}.")
            expected.write_text(rendered, encoding="utf-8")
        else:
            print(rendered, end="")
    except (OSError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
