"""Seal a prompt-only DeepSeek sample and replay exact default/low archives offline."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import shlex
import sys

import report_ai_galaxy as replay
from report_ai_galaxy_budget import ledger_snapshot
from publish_v3_evaluation_spec import COHORTS, PROJECT
from run_ai_galaxy import URL


EXCHANGE = PROJECT.with_name(PROJECT.name + "-claude-exchange")
RUN = PROJECT / "runs" / "comparison-v3-deepseek-reasoning"
MODEL = "deepseek-v4.1-flash-1017"
CAP = 16384
SALT = "scb-v3-deepseek-effort-sensitivity-v1"
VISIBLE = [f"q{index:02d}" for index in range(1, 7)]


def digest(data):
    return sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def build_plan(exchange):
    """Choose from public manifest IDs and hashes, with no response or outcome inputs."""
    pairs = []
    for cohort, (_, _, count) in COHORTS.items():
        version = f"scb-v3-{cohort}-{count}-opaque-direct"
        raw, manifest = replay.json_artifact(exchange / "spec" / version, "manifest.json")
        require(manifest["spec_version"] == version and manifest["expected_cases"] == count
                and manifest["view"] == "full" and manifest["numeric_mode"] == "direct",
                f"Unexpected public manifest for {cohort}.")

        def rank(batch):
            value = f"{SALT}\n{version}\n{batch['prompt_sha256']}\n{batch['batch_id']}"
            return digest(value.encode("ascii")), batch["batch_id"]

        candidates = [batch for batch in manifest["batches"] if batch["visible_case_ids"] == VISIBLE]
        require(candidates, f"No six-item batch in {cohort}.")
        batch = min(candidates, key=rank)
        batch_id = replay.safe_id(batch["batch_id"], "batch ID")
        require(len(batch_id) == 3 and batch_id.isascii() and batch_id.isdecimal(),
                f"Unexpected batch ID in {cohort}.")
        pairs.append({
            "cohort": cohort, "spec_version": version, "manifest_sha256": digest(raw), "batch_id": batch_id,
            "prompt_sha256": batch["prompt_sha256"], "selection_sha256": rank(batch)[0],
            "visible_case_ids": list(VISIBLE),
            "historical_default_parent": f"runs/comparison-ai-galaxy-v3/{MODEL}/direct-16k/{version}",
            "new_low_parent": f"runs/{RUN.name}/attempts/{MODEL}/{version}",
        })
    require(len(pairs) == 6 and len({pair["prompt_sha256"] for pair in pairs}) == 6,
            "The sample must contain six distinct six-item batches.")
    return {
        "protocol": SALT, "scope": "Post-hoc DeepSeek gateway reasoning sensitivity with historical controls.",
        "selection": "For each of six cohorts, take the six-case batch with smallest SHA-256 of "
                     "salt + LF + public spec_version + LF + frozen prompt_sha256 + LF + batch_id. "
                     "Break ties by batch ID. Only public manifests are used.",
        "provider": {"endpoint": URL, "requested_model": MODEL, "max_tokens_requested": CAP,
                     "stream_requested": False, "view": "full", "numeric_mode": "direct", "tools_requested": [],
                     "historical_reasoning_effort_requested": "gateway_default",
                     "comparison_reasoning_effort_requested": "low", "effective_reasoning_effort": None},
        "planned_batches": 6, "planned_items": 36, "max_new_calls": 6, "pairs": pairs,
    }


def seal(exchange, run):
    plan = build_plan(exchange)
    run.mkdir(parents=True, exist_ok=True)
    path = run / "freeze.json"
    with path.open("x", encoding="utf-8") as handle:
        json.dump({"sealed_at_utc": datetime.now(timezone.utc).isoformat(), "plan": plan},
                  handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return {"seal": str(path), "sha256": digest(path.read_bytes()),
            "selected": [[p["cohort"], p["batch_id"]] for p in plan["pairs"]]}


def load_contexts(exchange, plan):
    contexts = {}
    for pair in plan["pairs"]:
        version, cohort = pair["spec_version"], pair["cohort"]
        context = replay.load_spec(exchange / "spec" / version, PROJECT / "runs" / f"comparison-v3-{cohort}")
        manifest, manifest_sha, _, batches, *_ = context
        cases, visible, prompt = batches[pair["batch_id"]]
        require(manifest["spec_version"] == version and manifest_sha == pair["manifest_sha256"]
                and len(cases) == 6 and list(visible) == pair["visible_case_ids"]
                and digest(prompt) == pair["prompt_sha256"],
                f"The canonical study disagrees with the seal for {cohort}.")
        contexts[version] = context
    return contexts


def find_prior_lows(plan, contexts, ledger):
    targets = {}
    for pair in plan["pairs"]:
        batch = contexts[pair["spec_version"]][3][pair["batch_id"]]
        payload = {"model": MODEL, "max_tokens": CAP, "reasoning_effort": "low",
                   "messages": [{"role": "user", "content": batch[2].decode("utf-8")}]}
        targets.setdefault(pair["batch_id"], []).append((pair["spec_version"], payload))
    found = {}
    for path, model, _ in ledger:
        if model != MODEL or path.parent.name not in targets or not (PROJECT / path).is_file():
            continue
        _, request = replay.json_artifact(PROJECT, path.as_posix())
        for version, payload in targets[path.parent.name]:
            if request == payload:
                found.setdefault(version, []).append(path.parent.parent)
    return found


def inspect_arm(parent, pair, context, reservations, effort=None):
    manifest, manifest_sha, _, batches, _, aliases, map_evidence, parse_answer, score = context
    batch_id = pair["batch_id"]
    batch = batches[batch_id]
    path = parent / batch_id
    request = path / "request.json"
    reserved = reservations.get(request)
    state = {"prompt_sha256": pair["prompt_sha256"], "state": "unsubmitted"}
    rows = {}
    status = {}
    if not (PROJECT / request).is_file():
        if reserved is not None or (PROJECT / path).exists():
            state["state"] = "unresolved_archive"
    else:
        require(reserved is not None and reserved[0] == MODEL,
                f"Unverified shared budget reservation at {request}.")
        state, answers = replay.archive_batch(PROJECT, PROJECT / parent, MODEL, batch_id, batch,
                                              manifest, manifest_sha, parse_answer, CAP, False, effort)
        if "status_sha256" in state:
            _, status = replay.json_artifact(PROJECT, (path / "status.json").as_posix())
            require(status.get("conservative_budget_reservation_cny") == reserved[1]
                    and status.get("proxy_route") == "direct",
                    f"Status disagrees with the direct reservation for {path}.")
        if answers is not None:
            cases, visible, _ = batch
            for case, key in zip(cases, visible):
                canonical = {alias: excerpt["id"] for alias, excerpt in aliases(case).items()}
                grade = score(case, map_evidence(answers[key], canonical), "full")
                rows[key] = {"format": grade["checks"]["format"], "strict": grade["strict_pass"]}

    returned_model = state.get("returned_model")
    return {
        **state, "archive_attempt": path.as_posix(), "requested_model": MODEL,
        "requested_reasoning": effort or "gateway_default",
        "requested_max_tokens": CAP,
        "reserved": reserved is not None,
        "started_utc": status.get("started_utc"), "finished_utc": status.get("finished_utc"),
        "returned_model_matches": returned_model == MODEL if isinstance(returned_model, str) else None,
        "requested_transport": "nonstream",
        "terminal": "status_sha256" in state,
        "truncated": state.get("finish_reason") in ("length", "max_tokens") if "response_sha256" in state else None,
        "estimated_reported_usage_cny": replay.cost_record(MODEL, [state])["estimated_reported_usage_cny"],
        "parsed_exact_named_items": len(rows),
        "items": rows,
    }


def paired(default, low, name):
    counts = Counter()
    for key in VISIBLE:
        d = default["items"].get(key, {}).get(name, False)
        l = low["items"].get(key, {}).get(name, False)
        counts["both" if d and l else "default_only" if d else "low_only" if l else "neither"] += 1
    return counts


def paired_summary(counts, n_batches):
    n_items = 6 * n_batches
    return {
        "batches": n_batches, "items": n_items,
        **{key: counts[key] for key in ("both", "default_only", "low_only", "neither")},
        "low_minus_default_pp": 100 * (counts["low_only"] - counts["default_only"]) / n_items if n_items else None,
    }


def paired_add(totals, tests):
    for name, counts in tests.items():
        totals[name].update(counts)


def usage_delta(default, low):
    """Compute same-batch telemetry differences when both providers disclosed the field."""
    result = {}
    d, l = default.get("usage", {}), low.get("usage", {})
    for field in ("prompt_tokens", "completion_tokens"):
        if type(d.get(field)) is int and type(l.get(field)) is int:
            result[field] = l[field] - d[field]
    reasoning = [usage.get("completion_tokens_details") for usage in (d, l)]
    if all(isinstance(detail, dict) and type(detail.get("reasoning_tokens")) is int for detail in reasoning):
        result["reasoning_tokens"] = reasoning[1]["reasoning_tokens"] - reasoning[0]["reasoning_tokens"]
    d_cost, l_cost = (arm["estimated_reported_usage_cny"] for arm in (default, low))
    if d_cost is not None and l_cost is not None:
        result["estimated_reported_usage_cny"] = str(Decimal(l_cost) - Decimal(d_cost))
    return result


def arm_summary(arms):
    states = Counter(arm["state"] for arm in arms)
    scorable = [arm for arm in arms if arm["returned_model_matches"] is not False]
    return {
        "planned_batches": len(arms), "planned_items": 6 * len(arms),
        "reserved_batches": sum(arm["reserved"] for arm in arms),
        "terminal_batches": sum(arm["terminal"] for arm in arms),
        "calls_by_state": dict(states),
        "nonempty_assistant_text_batches": sum(bool(arm.get("nonempty_assistant_text")) for arm in arms),
        "parsed_exact_named_items": sum(arm["parsed_exact_named_items"] for arm in arms),
        "format_items": sum(row["format"] for arm in scorable for row in arm["items"].values()),
        "strict_items": sum(row["strict"] for arm in scorable for row in arm["items"].values()),
        "provider_truncated_batches": sum(arm["truncated"] is True for arm in arms),
        "completion_over_requested_cap_batches": sum(bool(arm.get("completion_tokens_above_requested_cap"))
                                                     for arm in arms),
        "explicit_returned_model_mismatches": len(arms) - len(scorable),
        "usage": replay.cost_record(MODEL, [arm for arm in arms if arm["terminal"] or arm["reserved"]]),
    }


def command(exchange, pair):
    spec = exchange / "spec" / pair["spec_version"]
    output = PROJECT / pair["new_low_parent"]
    argv = [sys.executable, str(PROJECT / "scripts" / "run_ai_galaxy.py"), "--spec", str(spec),
            "--output", str(output), "--model", MODEL, "--batches", pair["batch_id"],
            "--max-tokens", str(CAP), "--reasoning-effort", "low"]
    return {
        "cohort": pair["cohort"], "batch_id": pair["batch_id"], "cwd": str(PROJECT), "argv": argv,
        "shell": "cd " + shlex.quote(str(PROJECT)) + " && " + shlex.join(argv),
    }


def report(exchange, run):
    raw, sealed = replay.json_artifact(run, "freeze.json")
    plan = build_plan(exchange)
    require(sealed["plan"] == plan, "Sealed selection differs from the prompt-only manifest rule.")
    contexts = load_contexts(exchange, plan)
    entries, ledger = ledger_snapshot(PROJECT)
    entries = [(Path("runs") / path, model, reserve) for path, model, reserve in entries]
    reservations = {path: (model, reserve) for path, model, reserve in entries}
    prior_lows = find_prior_lows(plan, contexts, entries)
    results, pending_commands = [], []
    default_arms, low_arms = [], []
    names = ("strict", "format")
    all_terminal = {name: Counter() for name in names}
    jointly_parsed = {name: Counter() for name in names}
    n_terminal = n_parsed = 0
    for pair in plan["pairs"]:
        version = pair["spec_version"]
        context = contexts[version]
        default = inspect_arm(Path(pair["historical_default_parent"]), pair, context, reservations)
        new_parent = Path(pair["new_low_parent"])
        exact_prior = prior_lows.get(version, [])
        chosen_parent = exact_prior[0] if exact_prior else new_parent
        low = inspect_arm(chosen_parent, pair, context, reservations, effort="low")
        if low["state"] == "unsubmitted":
            pending_commands.append(command(exchange, pair))
        eligible = default["terminal"] and low["terminal"] and all(
            arm["returned_model_matches"] is not False for arm in (default, low))
        both_parsed = bool(default["items"] and low["items"])
        tests = {name: paired(default, low, name) for name in names} if eligible else {}
        if eligible:
            n_terminal += 1
            paired_add(all_terminal, tests)
            if both_parsed:
                n_parsed += 1
                paired_add(jointly_parsed, tests)
        default_arms.append(default)
        low_arms.append(low)
        results.append({
            **pair, "canonical_study_freeze_sha256": context[2], "default_historical": default, "explicit_low": low,
            "payload_verified_in_both_arms": all("request_sha256" in arm for arm in (default, low)),
            "intended_only_payload_change": {"added": {"reasoning_effort": "low"}},
            "low_attempt_origin": "separate_existing_archive" if chosen_parent != new_parent else "sealed_new_namespace",
            "additional_exact_low_reservations": [path.as_posix() for path in exact_prior[1:]],
            "both_terminal_eligible": eligible,
            "both_exact_envelopes": both_parsed,
            "paired": {name: paired_summary(counts, 1) for name, counts in tests.items()},
            "low_minus_default_usage": usage_delta(default, low) if eligible else {},
        })

    require(len(pending_commands) <= plan["max_new_calls"], "Unexpected number of paid command candidates.")
    return {
        "protocol": plan["protocol"], "frozen_plan_sha256": digest(raw), "sealed_at_utc": sealed["sealed_at_utc"],
        "planned_batches": plan["planned_batches"], "planned_items": plan["planned_items"],
        "provider": plan["provider"], "ledger_snapshot": ledger,
        "max_new_calls": plan["max_new_calls"],
        "historical_low_archives_reused": sum(result["low_attempt_origin"] == "separate_existing_archive"
                                               for result in results),
        "missing_new_low_call_count": len(pending_commands),
        "missing_low_commands": pending_commands,
        "conditions": {"default_historical": arm_summary(default_arms), "explicit_low": arm_summary(low_arms)},
        "pairs": results,
        "paired_both_terminal": {name: paired_summary(counts, n_terminal) for name, counts in all_terminal.items()},
        "paired_both_exact": {name: paired_summary(counts, n_parsed) for name, counts in jointly_parsed.items()},
        "primary_default_matrix_rows_replaced": 0,
        "interpretation": {
            "historical_control": "Defaults are prior requests. Provider load, routing and effective effort may vary "
                                  "with time. This sample measures descriptive requested-effort sensitivity.",
            "identical_input": "Both arms use the frozen nonstream single-user prompt. The explicit low field is "
                               "the only planned request payload difference.",
            "paired_metrics": "Terminal failures count as failures in the all-terminal pair denominator. The jointly "
                              "parsed subset conditions on exact named envelopes in both arms.",
            "provider_cost": "Estimates use reported prompt/completion telemetry at configured list rates. Effective "
                             "settings and settlement remain unavailable.",
            "inference": "Only six batch clusters. Within-batch items share transport and token budget.",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("seal", "report", "commands"), default="report", nargs="?")
    parser.add_argument("--exchange", type=Path, default=EXCHANGE)
    args = parser.parse_args()
    try:
        if args.action == "seal":
            result = seal(args.exchange.resolve(), RUN)
        else:
            result = report(args.exchange.resolve(), RUN)
            if args.action == "commands":
                result = {name: result[name] for name in (
                    "frozen_plan_sha256", "max_new_calls", "historical_low_archives_reused",
                    "missing_new_low_call_count", "missing_low_commands")}
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
