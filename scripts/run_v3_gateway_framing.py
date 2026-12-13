"""Seal, execute, or replay a post-hoc V3 Qwen gateway framing crossover."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
from pathlib import Path

import report_ai_galaxy as replay
import run_ai_galaxy as gateway
from publish_v3_evaluation_spec import COHORTS, PROJECT


EXCHANGE = PROJECT.with_name(PROJECT.name + "-claude-exchange")
RUN = PROJECT / "runs" / "comparison-v3-gateway-framing"
MODEL = "qwen3.8-flash"
CAP = 16384
MAX_CALLS = 16
SALT = "scb-v3-qwen-gateway-framing-v1"
MODES = ("stream", "nonstream")
VISIBLE = [f"q{index:02d}" for index in range(1, 7)]
TERMINAL_AUTH_HTTP = {401, 402, 403, 429}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def read_json(path):
    raw = path.read_bytes()
    return raw, replay.decode_json(raw)


def rank(kind, value):
    return digest(f"{SALT}\n{kind}\n{value}".encode("ascii"))


def build_plan(exchange):
    """Select using the public manifests alone, before loading any results."""
    sources = {}
    selected = []
    for cohort, (_, _, count) in COHORTS.items():
        version = f"scb-v3-{cohort}-{count}-opaque-direct"
        manifest_path = exchange / "spec" / version / "manifest.json"
        raw, manifest = read_json(manifest_path)
        require(manifest["spec_version"] == version and manifest["expected_cases"] == count
                and manifest["view"] == "full" and manifest["numeric_mode"] == "direct",
                f"Unexpected public manifest for {cohort}.")
        batches = [batch for batch in manifest["batches"] if batch["visible_case_ids"] == VISIBLE]
        require(len(batches) >= 2, f"Fewer than two six-case batches in {cohort}.")
        selected.append((version, cohort, batches))
        sources[version] = digest(raw)

    pairs = []
    for version, cohort, batches in sorted(selected, key=lambda row: (rank("cohort", row[0]), row[0]))[:4]:
        ordered = sorted(batches, key=lambda batch: (rank("prompt", batch["prompt_sha256"]), batch["batch_id"]))
        for index, batch in enumerate(ordered[:2]):
            batch_id = batch["batch_id"]
            require(len(batch_id) == 3 and batch_id.isascii() and batch_id.isdecimal()
                    and batch["prompt_path"] == f"batches/{batch_id}.prompt.txt",
                    f"Unexpected batch path for {version} {batch_id}.")
            pair_id = f"p{len(pairs) + 1:02d}"
            order = MODES if index == 0 else MODES[::-1]
            pairs.append({
                "pair_id": pair_id, "cohort": cohort, "spec_version": version, "batch_id": batch_id,
                "prompt_path": batch["prompt_path"], "prompt_sha256": batch["prompt_sha256"],
                "visible_case_ids": list(VISIBLE), "order": list(order),
                "slots": [
                    {"period": period, "framing": mode, "attempt_parent": f"attempts/{pair_id}/{period:02d}-{mode}"}
                    for period, mode in enumerate(order, 1)
                ],
            })
    require(len(pairs) == 8 and sum(len(pair["slots"]) for pair in pairs) == MAX_CALLS,
            "The crossover must contain eight two-period pairs.")
    require(len({pair["prompt_sha256"] for pair in pairs}) == len(pairs), "Repeated frozen input in the crossover.")
    return {
        "protocol": SALT,
        "scope": "Post-hoc transport-framing sensitivity study on existing V3 inputs.",
        "sampling": {
            "candidate_cohorts": 6,
            "cohorts_selected": 4,
            "batches_per_selected_cohort": 2,
            "cases_per_batch": 6,
            "cohort_rank": "Smallest SHA-256 of salt + LF + cohort + LF + manifest spec_version.",
            "batch_rank": "Within cohort, smallest SHA-256 of salt + LF + prompt + LF + prompt_sha256.",
            "tie_breakers": {"cohort": "spec_version", "batch": "batch_id"},
            "order": "Within each selected cohort the first ranked batch is streamed first and the second is not.",
            "inputs": "Public frozen manifest IDs and hashes. No scores or response fields inform selection.",
        },
        "provider": {"endpoint": gateway.URL, "model": MODEL, "max_tokens": CAP,
                     "reasoning_effort_requested": "gateway_default", "reasoning_effort_effective": None,
                     "messages": "A fresh single user message containing the exact frozen prompt",
                     "tools": [], "nonstream": "stream omitted",
                     "stream": {"stream": True, "stream_options": {"include_usage": True}}},
        "execution": {"max_paid_calls": MAX_CALLS, "sequential": True, "retry": "none",
                      "budget_reservations": "Shared gateway budget ledger",
                      "resume": "Execute only never-reserved gaps in the sealed order."},
        "manifest_sha256": sources,
        "pairs": pairs,
    }


def authenticate(exchange, plan):
    """Check selected bytes, canonical study freeze, private mapping and scorer."""
    contexts = {}
    for pair in plan["pairs"]:
        version = pair["spec_version"]
        spec = exchange / "spec" / version
        if version not in contexts:
            study = PROJECT / "runs" / f"comparison-v3-{pair['cohort']}"
            contexts[version] = replay.load_spec(spec, study)
        manifest, manifest_sha, _, batches, *_ = contexts[version]
        cases, visible, prompt = batches[pair["batch_id"]]
        require(manifest_sha == plan["manifest_sha256"][version]
                and manifest["spec_version"] == version
                and len(cases) == 6 and list(visible) == pair["visible_case_ids"]
                and digest(prompt) == pair["prompt_sha256"],
                f"Trusted replay differs from the seal for {pair['pair_id']}.")
    return contexts


def seal(exchange, run):
    plan = build_plan(exchange)
    authenticate(exchange, plan)
    run.mkdir(parents=True, exist_ok=True)
    path = run / "freeze.json"
    with path.open("x", encoding="utf-8") as handle:
        json.dump({"sealed_at_utc": datetime.now(timezone.utc).isoformat(), "plan": plan},
                  handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return path


def checked_plan(exchange, run):
    raw, sealed = read_json(run / "freeze.json")
    plan = build_plan(exchange)
    require(sealed["plan"] == plan, "The sealed plan differs from deterministic public manifest selection.")
    return sealed, digest(raw), authenticate(exchange, plan)


def budget_ledger():
    return (PROJECT / gateway.BUDGET_LOG).resolve()


def read_reservations(run, plan, ledger):
    expected = {
        (run / slot["attempt_parent"] / pair["batch_id"] / "request.json").resolve()
        for pair in plan["pairs"] for slot in pair["slots"]
    }
    require(len(expected) == MAX_CALLS, "Duplicate planned request path.")
    root = run.resolve()
    reservations = {}
    if not ledger.exists():
        return reservations
    with ledger.open(encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_SH)
        for line in handle:
            if not line.strip():
                continue
            row = replay.decode_json(line.encode("utf-8"))
            request = Path(row["request"]).resolve()
            if root not in request.parents:
                continue
            require(request in expected and request not in reservations,
                    f"Unsealed or duplicate reservation in the crossover: {request}.")
            require(row["model"] == MODEL, f"Reservation has a different model for {request}.")
            reservations[request] = row
    return reservations


def inspect_slot(run, pair, slot, context, reservations):
    manifest, manifest_sha, _, batches, _, aliases, map_evidence, parse_answer, score = context
    parent = run / slot["attempt_parent"]
    local = parent / pair["batch_id"]
    request = local / "request.json"
    reserve = reservations.get(request.resolve())
    status_path = local / "status.json"
    status = None
    strict_by_item = {}
    batch = batches[pair["batch_id"]]
    incomplete_without_request = not request.exists() and (reserve is not None or status_path.exists()
                                                              or (local.exists() and any(local.iterdir())))
    if incomplete_without_request:
        archive = {"id": pair["batch_id"], "state": "unresolved", "prompt_sha256": pair["prompt_sha256"]}
    elif not request.exists():
        archive = {"id": pair["batch_id"], "state": "unsubmitted", "prompt_sha256": pair["prompt_sha256"]}
    else:
        require(reserve is not None, f"Request archive lacks matching budget reservation: {request}.")
        archive, answers = replay.archive_batch(run, parent, MODEL, pair["batch_id"], batch, manifest,
                                                manifest_sha, parse_answer, CAP, slot["framing"] == "stream")
        if "status_sha256" in archive:
            _, status = read_json(status_path)
            require(status["conservative_budget_reservation_cny"] == reserve["reserved_cny"]
                    and status.get("proxy_route") == "direct",
                    f"Request metadata lacks matching direct-route reservation: {status_path}.")
        if answers is not None:
            cases, visible, _ = batch
            for case, key in zip(cases, visible):
                canonical = {alias: row["id"] for alias, row in aliases(case).items()}
                strict_by_item[key] = score(case, map_evidence(answers[key], canonical), "full")["strict_pass"]

    artifacts = {}
    for name in ("request.json", "status.json", "provider-response.sse", "provider-response.json",
                 "decoded-response.json", "response.txt"):
        path = local / name
        if path.exists():
            raw = path.read_bytes()
            artifacts[name] = {"sha256": digest(raw), "bytes": len(raw)}
    return {
        **slot, "archive": archive, "artifacts": artifacts, "reservation": reserve,
        "started_utc": status.get("started_utc") if status else None,
        "finished_utc": status.get("finished_utc") if status else None,
        "provider_id": status.get("provider_id") if status else None,
        "provider_request_id_header": status.get("request_id_header") if status else None,
        "requested_model": MODEL,
        "returned_model_matches_requested": archive.get("returned_model") == MODEL
        if isinstance(archive.get("returned_model"), str) else None,
        "exact_envelope_parsed": bool(strict_by_item),
        "strict_by_visible_case_id": strict_by_item,
    }


def inspect(run, plan, contexts, ledger):
    reservations = read_reservations(run, plan, ledger)
    inspected = []
    unfinished = False
    previous_end = None
    for pair in plan["pairs"]:
        results = []
        for slot in pair["slots"]:
            result = inspect_slot(run, pair, slot, contexts[pair["spec_version"]], reservations)
            state = result["archive"]["state"]
            require(not unfinished or state == "unsubmitted",
                    f"Attempt outside the sealed sequential order at {pair['pair_id']} period {slot['period']}.")
            if state in {"unsubmitted", "pending", "unresolved"}:
                unfinished = True
            else:
                start, end = result["started_utc"], result["finished_utc"]
                require(isinstance(start, str) and isinstance(end, str)
                        and datetime.fromisoformat(start) <= datetime.fromisoformat(end)
                        and (previous_end is None or previous_end <= datetime.fromisoformat(start)),
                        f"Attempt timestamps violate the sealed order at {pair['pair_id']} period {slot['period']}.")
                previous_end = datetime.fromisoformat(end)
            results.append(result)
        inspected.append((pair, results))
    return inspected, len(reservations)


def paired_counts(a, b):
    counts = Counter()
    for visible in VISIBLE:
        stream, nonstream = a.get(visible, False), b.get(visible, False)
        label = ("both" if nonstream else "stream_only") if stream else ("nonstream_only" if nonstream else "neither")
        counts[label] += 1
    return counts


def paired_summary(counts, batch_count):
    n = sum(counts.values())
    return {
        "batches": batch_count, "items": n,
        **{key: counts[key] for key in ("both", "stream_only", "nonstream_only", "neither")},
        "stream_strict": counts["both"] + counts["stream_only"],
        "nonstream_strict": counts["both"] + counts["nonstream_only"],
        "stream_minus_nonstream_percentage_points": (
            100 * (counts["stream_only"] - counts["nonstream_only"]) / n if n else None
        ),
    }


def report(exchange, run):
    sealed, seal_sha, contexts = checked_plan(exchange, run)
    plan = sealed["plan"]
    inspected, reserved = inspect(run, plan, contexts, budget_ledger())
    by_framing = {mode: [] for mode in MODES}
    result = []
    attempt_counts, parsed_counts = Counter(), Counter()
    completed, both_parsed = 0, 0
    for pair, slots in inspected:
        a, b = (next(slot for slot in slots if slot["framing"] == mode) for mode in MODES)
        for slot in slots:
            by_framing[slot["framing"]].append(slot)
        terminal = all(slot["finished_utc"] is not None for slot in slots)
        both_exact_envelopes = all(slot["exact_envelope_parsed"] for slot in slots)
        identity_admissible = all(slot["returned_model_matches_requested"] is not False for slot in slots)
        paired = paired_counts(a["strict_by_visible_case_id"], b["strict_by_visible_case_id"])
        if terminal and identity_admissible:
            attempt_counts.update(paired)
            completed += 1
            if both_exact_envelopes:
                parsed_counts.update(paired)
                both_parsed += 1
        result.append({
            **pair, "slots": slots, "both_periods_terminal": terminal,
            "both_exact_envelopes": both_exact_envelopes, "identity_admissible": identity_admissible,
            "verified_study_freeze_sha256": contexts[pair["spec_version"]][2],
            "paired_strict": paired_summary(paired, 1) if terminal and identity_admissible else None,
        })

    conditions = {}
    for mode, slots in by_framing.items():
        archives = [slot["archive"] for slot in slots]
        scored = [slot for slot in slots if slot["returned_model_matches_requested"] is not False]
        conditions[mode] = {
            "planned_calls": len(slots), "planned_items": len(slots) * 6,
            "reserved_calls": sum(slot["reservation"] is not None for slot in slots),
            "terminal_calls": sum(slot["finished_utc"] is not None for slot in slots),
            "calls_by_state": dict(Counter(archive["state"] for archive in archives)),
            "observed_response_encodings": dict(Counter(archive["response_encoding"] for archive in archives
                                                         if "response_encoding" in archive)),
            "returned_model_ids": sorted({archive["returned_model"] for archive in archives
                                          if isinstance(archive.get("returned_model"), str)}),
            "identity_mismatch_calls": sum(slot["returned_model_matches_requested"] is False for slot in slots),
            "nonempty_assistant_text_calls": sum(bool(archive.get("nonempty_assistant_text"))
                                                 for archive in archives),
            "exact_envelope_calls": sum(slot["exact_envelope_parsed"] for slot in slots),
            "parsed_exact_id_items": 6 * sum(slot["exact_envelope_parsed"] for slot in slots),
            "strict_items": sum(sum(slot["strict_by_visible_case_id"].values()) for slot in scored),
            "completion_over_requested_cap_calls": [
                {"attempt_parent": slot["attempt_parent"], "batch_id": slot["archive"]["id"],
                 "completion_tokens": slot["archive"]["usage"]["completion_tokens"]}
                for slot in slots if slot["archive"].get("completion_tokens_above_requested_cap")
            ],
            "usage": replay.cost_record(MODEL, [archive for archive in archives
                                               if archive["state"] not in {"unsubmitted", "unresolved"}]),
        }
    return {
        "protocol": plan["protocol"], "sealed_at_utc": sealed["sealed_at_utc"], "freeze_sha256": seal_sha,
        "design": plan["scope"], "provider": plan["provider"], "planned_batches": 8, "planned_items": 48,
        "planned_max_paid_calls": MAX_CALLS, "recorded_paid_call_reservations": reserved,
        "conditions": conditions, "pairs": result,
        "paired_terminal_strict": paired_summary(attempt_counts, completed),
        "paired_both_exact_envelopes_strict": paired_summary(parsed_counts, both_parsed),
        "interpretation": {
            "paired_terminal_strict": "Both requests terminal. Missing, unusable and incorrect items count as failures.",
            "paired_both_exact_envelopes_strict": "Descriptive subset conditioned on both exact-ID responses parsing.",
            "provider_identity": "An explicit model-ID mismatch excludes its pair from paired summaries.",
            "uncertainty": "Only eight paired batch clusters across four cohorts. Items within a batch share one call "
                           "and one failure process. Report paired batch results without item-level independence or "
                           "generalizing to the 400-case study. Gateway routing and default effort remain undisclosed.",
        },
    }


def execute(exchange, run, max_new):
    """Run only explicit sealed gaps and never issue a replacement call."""
    sealed, _, contexts = checked_plan(exchange, run)
    plan = sealed["plan"]
    ledger = budget_ledger()
    gateway.BUDGET_LOG = ledger
    with (run / ".run-lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inspected, reserved = inspect(run, plan, contexts, ledger)
        issued = []
        for pair, slots in inspected:
            for slot in slots:
                if slot["finished_utc"] is not None:
                    continue
                if slot["archive"]["state"] != "unsubmitted":
                    raise ValueError(f"Pending or unresolved call in {slot['attempt_parent']}. Preserve it for audit.")
                if len(issued) == max_new:
                    return issued
                require(reserved + len(issued) < MAX_CALLS, "The sealed paid call ceiling has been reached.")
                spec = exchange / "spec" / pair["spec_version"]
                parent = run / slot["attempt_parent"]
                empty = parent / pair["batch_id"]
                if empty.exists():
                    empty.rmdir()
                rows = gateway.submit(spec, parent, MODEL, [pair["batch_id"]],
                                      stream=slot["framing"] == "stream", max_tokens=CAP)
                require(len(rows) == 1, "Gateway wrapper did not return one terminal status.")
                issued.append({"pair_id": pair["pair_id"], "period": slot["period"], "framing": slot["framing"],
                               "transport_error": rows[0]["transport_error"], "http_status": rows[0].get("http_status")})
                if rows[0].get("http_status") in TERMINAL_AUTH_HTTP:
                    return issued
        return issued


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("seal", "report", "run"))
    parser.add_argument("--exchange", type=Path, default=EXCHANGE)
    parser.add_argument("--max-new", type=int, default=MAX_CALLS, help="Call limit for this invocation of run.")
    args = parser.parse_args()
    exchange = args.exchange.resolve()
    try:
        if args.action == "seal":
            path = seal(exchange, RUN)
            result = {"seal": str(path), "sha256": digest(path.read_bytes())}
        elif args.action == "report":
            result = report(exchange, RUN)
        else:
            require(1 <= args.max_new <= MAX_CALLS, "Choose an invocation ceiling from 1 to 16.")
            result = {"issued": execute(exchange, RUN, args.max_new)}
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
