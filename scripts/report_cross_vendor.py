"""Report verified masked direct runs without invoking a model or altering results."""

import argparse
from collections import Counter, defaultdict
from math import comb
from pathlib import Path
import json
import sys


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from import_claude_delivery import (
    VERSION, checked_member, decode_json, digest, load_command, make_study_context, provider_records, provider_signals,
    subagent_trace,
)


GPT = {
    "luna": "gpt-6-luna",
    "terra": "gpt-6.1-terra",
    "sol": "gpt-6.2-sol",
    "sol-61": "gpt-6.1-sol",
}
FLAGS = ("execution_error", "parse_error", "model_violation")
SUBSETS = ("authored", "wdi", "all")


def read(path):
    return decode_json(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def corpus(study, exchange):
    cfg, batches, manifest_hash, _, _, _, score, _ = make_study_context(study, exchange)
    cases = {case["id"]: case for batch in batches.values() for case in batch["cases"]}
    authored = [key for key in cfg["case_ids"] if not key.startswith("wdi-")]
    wdi = [key for key in cfg["case_ids"] if key.startswith("wdi-")]
    require(len(cases) == 120 and len(authored) == 90 and len(wdi) == 30,
            "Expected the frozen 90 authored and 30 WDI cases.")
    return cfg, batches, cases, score, manifest_hash, {"all": cfg["case_ids"], "authored": authored, "wdi": wdi}


def partition(study, filename, batches):
    path = study / filename
    data = path.read_bytes()
    ids = [decode_json(line)["id"] for line in data.splitlines() if line.strip()]
    matched = {tuple(b["ids"]): b for b in batches.values()}
    size = len(next(iter(batches.values()))["ids"])
    chunks = [tuple(ids[i:i + size]) for i in range(0, len(ids), size)]
    require(all(chunk in matched for chunk in chunks) and len(ids) == len(set(ids)),
            f"{filename}: source input does not partition the shared batches.")
    return [matched[chunk] for chunk in chunks], filename, digest(data)


def config_matches(directory, cfg, expected, local_batches, backend, model):
    require(isinstance(cfg["run_id"], str) and cfg["run_id"], f"{directory}: empty run ID.")
    require(cfg["model"] == model and cfg["backend"] == backend, f"{directory}: wrong run identity.")
    for key in ("view", "numeric_mode", "prompt_protocol", "batch_size"):
        require(cfg[key] == expected[key], f"{directory}: {key} differs from the manifest.")
    require(cfg["case_ids"] == [key for batch in local_batches for key in batch["ids"]]
            and cfg["expected_batches"] == len(local_batches), f"{directory}: wrong planned cases or batches.")


def validate_rows(call, batch, score, path, imported):
    ids = [row["id"] for row in call["rows"]]
    require(len(ids) == len(set(ids)), f"{path}: duplicate scored case.")
    require(ids == [key for key in batch["ids"] if key in set(ids)], f"{path}: scored case membership differs.")
    omitted = set(batch["ids"]) - set(ids)
    reported_missing = call.get("batch_envelope_error", {}).get("missing_visible_case_ids", [])
    if imported:
        visible_missing = {token for token, key in zip(batch["visible"], batch["ids"]) if key in omitted}
        require(set(reported_missing) == visible_missing, f"{path}: missing rows disagree with the imported envelope.")
    else:
        require(not omitted, f"{path}: an attempted GPT batch is missing recorded rows.")
    by_id = {case["id"]: case for case in batch["cases"]}
    rows = {}
    for row in call["rows"]:
        case = by_id[row["id"]]
        require(row["family"] == case["family"] and row["call_id"] == call["call_id"],
                f"{path}: row metadata differs from the frozen case.")
        require(all((flag in row) == (flag in call) for flag in FLAGS), f"{path}: row status differs from its batch.")
        require(row["score"] == score(case, row["answer"], "full"),
                f"{path}: saved scores differ from the frozen direct scorer.")
        rows[row["id"]] = row
    return rows, omitted


def run_rows(directory, cfg, batches, score, imported=False):
    expected = {f"call-{i:03d}.json": batch for i, batch in enumerate(batches, start=1)}
    rows, attempted, omitted, calls = {}, set(), set(), {}
    for path in sorted(directory.glob("call-*.json")):
        require(path.name in expected, f"{path}: call is outside the configured run.")
        batch = expected[path.name]
        call = read(path)
        prefix = f"{cfg['run_id']}-{path.stem.removeprefix('call-')}"
        require(call["cases"] == batch["ids"] and call["backend"] == cfg["backend"]
                and (call["call_id"] == prefix or call["call_id"].startswith(prefix + "-")),
                f"{path}: call membership or run identity differs.")
        require(call["prompt"].encode("utf-8") == batch["prompt"], f"{path}: user prompt differs from the public spec.")
        batch_rows, missing = validate_rows(call, batch, score, path, imported)
        require(not attempted.intersection(batch["ids"]), f"{path}: duplicate attempted case.")
        attempted.update(batch["ids"])
        rows.update(batch_rows)
        omitted.update(missing)
        calls[path.stem.removeprefix("call-")] = call
    return rows, attempted, omitted, calls


def component(directory, cfg, parts, score, imported=False):
    rows, attempted, omitted, calls = run_rows(directory, cfg, parts, score, imported)
    summary_path = directory / "summary.json"
    summary = read(summary_path) if summary_path.is_file() else {}
    return {
        "rows": rows, "attempted": attempted, "omitted": omitted, "calls": calls,
        "info": {
            "path": str(directory), "run_id": cfg["run_id"], "planned_batches": len(parts),
            "attempted_batches": len(calls), "has_runner_summary": summary_path.is_file(),
            "batch_envelope_errors": sum("batch_envelope_error" in call for call in calls.values()),
            "recorded_retries": summary.get("recorded_retries"),
            "retained_transport_failure_attempts": summary.get("retained_transport_failure_attempts"),
            "attempts_after_first_reply": summary.get("attempts_after_first_reply"),
        },
    }


def merge(model, parts, reasons, provider, allow_transport_retry=False):
    merged = {"model": model, "rows": {}, "attempted": set(), "omitted": set(), "parts": [],
              "settings_limitations": sorted(set(reasons)), "provider": provider,
              "retried_transport_case_ids": set()}
    run_ids = set()
    for part in parts:
        overlap = merged["attempted"].intersection(part["attempted"])
        require(allow_transport_retry or not overlap, f"{model}: duplicate attempted cases across parts.")
        rows_to_add = dict(part["rows"])
        for case_id in overlap:
            previous = merged["rows"].get(case_id)
            current = rows_to_add.get(case_id)
            require(
                previous is not None and current is not None
                and ("execution_error" in previous or "execution_error" in current),
                f"{model}: duplicate returned outcomes or incomplete retry evidence for {case_id}.",
            )
            if "execution_error" not in previous:
                del rows_to_add[case_id]
            merged["retried_transport_case_ids"].add(case_id)
        run_id = part["info"]["run_id"]
        require(run_id not in run_ids, f"{model}: duplicated run ID across parts.")
        run_ids.add(run_id)
        merged["attempted"].update(part["attempted"])
        merged["rows"].update(rows_to_add)
        merged["omitted"].update(part["omitted"])
        merged["parts"].append(part["info"])
    return merged


def gpt_condition(study, short, expected, source_parts, score):
    model = GPT[short]
    components, reasons = [], []
    for name, parts, file, fingerprint in source_parts:
        directory = study / name
        if not (directory / "config.json").is_file():
            require(not any(directory.glob("call-*.json")), f"{directory}: calls exist without a configuration.")
            reasons.append(f"No configuration recorded for {name}.")
            continue
        cfg = read(directory / "config.json")
        config_matches(directory, cfg, expected, parts, "codex", model)
        hashes = cfg["source_hashes"]
        if file is None:
            require(hashes == expected["source_hashes"] and cfg["seed"] == expected["seed"],
                    f"{directory}: full-run data fingerprints or seed differ.")
        else:
            require({Path(key).name: value for key, value in hashes.items()} == {file: fingerprint}
                    and len(hashes) == 1 and cfg["seed"] is None, f"{directory}: partition data fingerprints or seed differ.")
        for key in ("effort", "timeout_seconds", "local_output_token_cap"):
            if key not in cfg or cfg[key] != expected[key]:
                reasons.append(f"{name}: configured {key} is unknown or differs from the reference.")
        part = component(directory, cfg, parts, score)
        for call in part["calls"].values():
            if "execution_error" in call:
                continue
            meta = call.get("model_metadata", {})
            require(meta.get("model", model) == model, f"{directory}: provider wrapper reports a different requested model.")
            if meta.get("model") is None or meta.get("effort") != expected["effort"]:
                reasons.append(f"{name}: model or effort telemetry missing or differs from the reference.")
        part["info"]["configured_effort"] = cfg.get("effort")
        part["info"]["configured_timeout_seconds"] = cfg.get("timeout_seconds")
        components.append(part)
    return merge(model, components, reasons, {"interface": "Codex subscription CLI", "requested_model": model})


def import_paths(study, explicit):
    root = study / "claude-imports" / VERSION
    paths = explicit or sorted(path for path in root.glob("*/*") if path.is_dir()
                               and not any(piece.startswith(".") for piece in path.relative_to(root).parts))
    resolved = [path.resolve() for path in paths]
    require(len(resolved) == len(set(resolved)), "A Claude import directory was selected more than once.")
    return resolved


def verify_imported_calls(directory, exchange, part, complete, inventory, route):
    attempts = {(item["batch_id"], item["attempt"]): item for item in complete["attempts"]}
    require(len(attempts) == len(complete["attempts"]), f"{directory}: duplicate provider attempts.")
    deviations = {}
    for batch_id, call in part["calls"].items():
        item = attempts[batch_id, call["delivery_attempt"]]
        require(inventory[batch_id]["selected_status"] == item["status"]
                and ("execution_error" in call) == (item["status"] == "transport_error"),
                f"{directory}: batch {batch_id} attempt status differs from the delivery.")
        prefix = f"attempts/{batch_id}-{item['attempt']:03d}"
        request = checked_member(directory, prefix + ".request.txt", item["request_sha256"])
        raw = checked_member(directory, prefix + ".provider.raw", item["provider_record_sha256"])
        require(request == call["prompt"].encode("utf-8")
                and call["provider_record_sha256"] == item["provider_record_sha256"],
                f"{directory}: batch {batch_id} request or provider fingerprint differs.")
        transcript = provider_records(raw)
        responses, signals, capabilities = provider_signals(transcript)
        response_bytes = None
        if item["response_sha256"] is not None:
            response_bytes = checked_member(directory, prefix + ".response.txt", item["response_sha256"])
            response = response_bytes.decode("utf-8")
            require(call["response"] == response and (route == "subagent" or not responses or response in responses),
                    f"{directory}: batch {batch_id} response differs from the archived provider reply.")
        else:
            require(call["response"] is None, f"{directory}: batch {batch_id} has an unsupported response.")
        closed = route == "direct" and bool(capabilities) and all(capabilities) and not (signals or item["tool_calls"])
        require(call.get("closed_tool_policy_verified") is closed,
                f"{directory}: batch {batch_id} closed-tool attestation disagrees with the provider archive.")
        if route == "subagent":
            prompt_path = exchange / "spec" / VERSION / "batches" / f"{batch_id}.prompt.txt"
            trace = subagent_trace(transcript, item, request, response_bytes, prompt_path, complete["model_id"])
            signals.extend(name for name in trace if name not in signals)
            returned = item["status"] == "ok"
            require(call.get("subagent_deviations") == {
                "tool_calls": item["tool_calls"], "provider_tool_signals": signals, "reported_wrapper": item.get("wrapper"),
            } and call.get("provider_response_text_matches") is (True if returned else None)
                and call.get("provider_response_text_available") is (returned or bool(responses)),
                f"{directory}: batch {batch_id} deviation inventory differs from the provider archive.")
            deviations[batch_id] = {
                "reported_tool_calls": len(item["tool_calls"]), "provider_tool_signals": signals,
                "has_reported_wrapper": bool(transcript["wrapper_instruction"]),
                "verified_prompt_read_and_handback": returned,
                "provider_response_text_matches": call.get("provider_response_text_matches"),
            }
    return deviations


def imported_condition(directory, exchange, cfg, batches, score, manifest_hash):
    metadata = read(directory / "import-record.json")
    config = read(directory / "config.json")
    complete_bytes = (directory / "COMPLETE.json").read_bytes()
    complete = decode_json(complete_bytes)
    model = config["model"]
    require(metadata["spec_version"] == complete["spec_version"] == VERSION
            and metadata["manifest_sha256"] == complete["manifest_sha256"] == manifest_hash
            and metadata["complete_sha256"] == digest(complete_bytes), f"{directory}: import is not tied to this manifest.")
    require(model == complete["model_id"] == directory.parent.name
            and config["run_id"] == complete["run_id"] == directory.name,
            f"{directory}: import identity does not match the delivery.")
    require(metadata["provider_settings"] == complete["provider_settings"] == config["provider_settings"]
            and metadata["interface"] == complete["interface"] == config["interface"],
            f"{directory}: import settings disagree with the delivery.")
    require(all(config[key] == cfg[key] for key in ("source_hashes", "seed")),
            f"{directory}: imported data fingerprints or seed differ.")
    command_id = config["command_id"]
    command_bytes, command = load_command(exchange, complete, command_id, cfg, batches)
    require(command_id == metadata["command_id"] and metadata["command_sha256"] == digest(command_bytes)
            and (directory / "COMMAND.json").read_bytes() == command_bytes,
            f"{directory}: imported authorization differs from the published command.")
    route = command.get("route", "direct")
    deviated = route == "subagent"
    require(config.get("route", "direct") == metadata.get("route", "direct") == route
            and metadata["tool_policy"] == complete["tool_policy"], f"{directory}: imported route metadata differs.")
    if deviated:
        condition = "claude-subagent-deviated"
        require(config.get("formal_pairing_eligible") is False and metadata.get("formal_pairing_eligible") is False,
                f"{directory}: desktop subagent route is missing its pairing exclusion.")
        expected = {**cfg, "prompt_protocol": cfg["prompt_protocol"] + "-subagent-deviated"}
    else:
        condition, expected = "claude-exchange", cfg
    ordered_batches = list(batches.values())
    config_matches(directory, config, expected, ordered_batches, condition, model)
    part = component(directory, config, ordered_batches, score, imported=True)
    inventory = metadata["inventory"]
    require(set(inventory) == set(part["calls"]) and all(
        call["delivery_attempt"] == inventory[batch]["selected_attempt"]
        for batch, call in part["calls"].items()
    ), f"{directory}: selected attempts differ from the verified import inventory.")
    raw_deviations = verify_imported_calls(directory, exchange.resolve(), part, complete, inventory, route)

    successful = [key for key, call in part["calls"].items() if "execution_error" not in call]
    verified = [key for key in successful if part["calls"][key].get("closed_tool_policy_verified") is True]
    coverage = metadata["command_coverage"]
    expected_coverage = {
        "authorized_batch_ids": command["batch_ids"],
        "authorized_cases": sum(len(batches[key]["ids"]) for key in command["batch_ids"]),
        "attempted_batch_ids": sorted(part["calls"]), "returned_batch_ids": sorted(successful),
        "issued_cases": len(part["attempted"]), "matrix_planned_cases": len(cfg["case_ids"]),
        "scored_cases": sum("execution_error" not in row for row in part["rows"].values()),
    }
    require(coverage == expected_coverage and set(part["calls"]).issubset(command["batch_ids"]),
            f"{directory}: imported coverage differs from the authorized batches or their recorded outcomes.")
    require(metadata.get("selected_successful_batches") == sorted(successful)
            and metadata.get("closed_tool_policy_verified_successful_batches") == sorted(verified),
            f"{directory}: per-batch tool verification differs from the import metadata.")
    observed_closed = bool(successful) and successful == verified
    gate = (not deviated and metadata["tool_policy"] == complete["tool_policy"] == "disabled"
            and metadata.get("closed_tool_policy_verified") is True and observed_closed)
    require(config.get("formal_pairing_eligible", gate) is gate and metadata.get("formal_pairing_eligible", gate) is gate,
            f"{directory}: imported pairing eligibility differs from the verified route and tool policy.")
    part["info"].update(command_id=command_id, command_sha256=digest(command_bytes), command_coverage=coverage,
                        closed_tool_policy_verified=gate, route=route, formal_pairing_eligible=gate)
    if deviated:
        part["info"].update(route_deviations=metadata["route_deviations"], subagent_batches=raw_deviations)
    settings = metadata["provider_settings"]
    provider = {
        "interface": metadata["interface"],
        **{key: settings.get(key) for key in (
            "requested_model", "resolved_model", "reasoning_effort", "max_output_tokens",
            "fresh_session_per_batch", "system_instructions_matched",
        )},
        "has_reported_system_instructions": bool(settings.get("system_instructions")),
        "closed_tool_policy_verified": metadata.get("closed_tool_policy_verified"),
    }
    reasons = list(settings.get("settings_limitations", []))
    if settings.get("reasoning_effort") != cfg["effort"]:
        reasons.append("Actual reasoning setting is unknown or differs from the requested reference level.")
    if settings.get("resolved_model") is None:
        reasons.append("Resolved provider model ID is unknown.")
    if settings.get("max_output_tokens") is None:
        reasons.append("Provider output token limit is unknown.")
    elif settings["max_output_tokens"] != cfg["local_output_token_cap"]:
        reasons.append("The Claude and GPT runners do not have a matched output token limit.")
    if settings.get("system_instructions_matched") is not True:
        reasons.append("System instruction equivalence to the GPT runner was not established.")
    if settings.get("fresh_session_per_batch") is not True:
        reasons.append("Fresh-session isolation for every provider call was not established.")
    if deviated:
        reasons.append("Desktop subagent used a task wrapper, inherited system instructions and the Read tool.")
    elif not gate:
        reasons.append("Importer did not positively verify an empty tool policy for every successful batch.")
    return merge(model, [part], reasons, provider), "paired" if gate else condition


def merge_imports(model, runs):
    components = [{**run, "info": run["parts"][0]} for run in runs]
    reasons = [reason for run in runs for reason in run["settings_limitations"]]
    settings = [run["provider"] for run in runs]
    provider = settings[0]
    if any(current != provider for current in settings[1:]):
        reasons.append("Provider settings differ across this model's authorized commands.")
        provider = {"settings_by_run": dict(zip((run["parts"][0]["run_id"] for run in runs), settings))}
    return merge(model, components, reasons, provider, allow_transport_retry=True)


def metric(planned, evaluated, right):
    return {"planned": planned, "evaluated": evaluated, "correct": right,
            "rate_evaluated": right / evaluated if evaluated else None,
            "rate_planned": right / planned if planned else None}


def summarize(run, ids, cases):
    rows = run["rows"]
    scored = {key: rows[key]["score"] for key in ids if key in rows and "execution_error" not in rows[key]}
    attempted = len(set(ids).intersection(run["attempted"]))
    planned = len(ids)
    scored_count = len(scored)
    result = {
        "planned": planned, "attempted": attempted, "scored": scored_count,
        "unattempted": planned - attempted,
        "attempted_missing_case_rows": len(set(ids).intersection(run["omitted"])),
        **{name: sum(key in rows and flag in rows[key] for key in ids) for flag, name in zip(
            FLAGS, ("execution_errors", "parse_errors", "model_policy_violations"),
        )},
        "format_failures": sum(not score["checks"]["format"] for score in scored.values()),
    }
    full = {"strict": lambda s: s["strict_pass"], "verdict_and_repair": lambda s: s["verdict_and_repair"],
            **{key: lambda s, key=key: s["checks"][key] for key in (
                "verdict", "repair", "evidence_coverage", "evidence_precision", "format",
            )}}
    result["metrics"] = {key: metric(planned, scored_count, sum(test(s) for s in scored.values()))
                         for key, test in full.items()}
    numeric = [key for key in ids if cases[key].get("numeric_target") is not None]
    numeric_groups = {"numeric": numeric,
                      "calculable": [key for key in numeric if cases[key]["gold"].get("numeric_result") is not None],
                      "abstention": [key for key in numeric if cases[key]["gold"].get("numeric_result") is None]}
    for name, keys in numeric_groups.items():
        evaluated = [scored[key] for key in keys if key in scored]
        result["metrics"][name] = metric(len(keys), len(evaluated), sum(s["checks"]["numeric_result"] for s in evaluated))
    result["mean_evidence_group_recall"] = (sum(s["evidence_group_recall"] for s in scored.values()) / scored_count
                                             if scored_count else None)
    confusion = {label: Counter() for label in ("valid", "invalid", "insufficient")}
    for evaluation in scored.values():
        confusion[evaluation["gold_verdict"]][evaluation["predicted_verdict"]] += 1
    label_counts = {label: sum(predictions.values()) for label, predictions in confusion.items()}
    f1 = [2 * predictions[label] / (label_counts[label] + sum(row[label] for row in confusion.values()))
          for label, predictions in confusion.items() if label_counts[label]]
    result.update(verdict_macro_f1=sum(f1) / len(f1) if f1 else None, gold_label_counts=label_counts,
                  confusion={label: dict(row) for label, row in confusion.items()})
    return result


def strict_pairs(left, right, ids, cases, interval, cluster, reps, seed):
    counts, groups = Counter(), defaultdict(list)
    left_rows, right_rows = left["rows"], right["rows"]
    joint_attempted = len(set(ids).intersection(left["attempted"], right["attempted"]))
    incomplete = execution_errors = 0
    for key in ids:
        a, b = left_rows.get(key), right_rows.get(key)
        if a is None or b is None:
            incomplete += 1
            continue
        if "execution_error" in a or "execution_error" in b:
            execution_errors += 1
            continue
        x, y = a["score"]["strict_pass"], b["score"]["strict_pass"]
        counts[(x, y)] += 1
        groups[cluster(cases[key]["family"])].append(int(y) - int(x))
    only_left, only_right = counts[(True, False)], counts[(False, True)]
    n, discordant = sum(counts.values()), only_left + only_right
    exact = min(1.0, 2 * sum(comb(discordant, i) for i in range(min(only_left, only_right) + 1)) / 2**discordant)
    return {
        "planned_pairs": len(ids), "joint_attempted_pairs": joint_attempted, "paired_scored": n,
        "pairs_without_two_case_rows": incomplete, "pairs_with_execution_errors": execution_errors,
        "left_correct": counts[(True, True)] + only_left, "right_correct": counts[(True, True)] + only_right,
        "discordant": discordant,
        "paired_counts": {"both": counts[(True, True)], "left_only": only_left, "right_only": only_right,
                          "neither": counts[(False, False)]},
        "right_minus_left": (only_right - only_left) / n if n else None,
        "source_clusters": len(groups), "source_cluster_bootstrap_95_interval": interval(groups, reps, seed),
        "paired_exact_mcnemar_p_unadjusted_descriptive": exact if n else None,
    }


def describe(run, cases, cohorts):
    return {"model": run["model"], "provider": run["provider"], "parts": run["parts"],
            "fully_comparable_settings": not run["settings_limitations"],
            "settings_limitations": run["settings_limitations"],
            "status": "complete" if len(run["attempted"]) == len(cases) and all(
                part["has_runner_summary"] for part in run["parts"]
            ) else "partial" if run["attempted"] else "unattempted",
            "cohorts": {name: summarize(run, cohorts[name], cases) for name in SUBSETS}}


def report(study, exchange, imported_dirs=(), reps=5000, seed=113):
    cfg, batches, cases, score, manifest_hash, cohorts = corpus(study, exchange)
    from comparison_bench.study import _interval, _source_cluster

    first = partition(study, "repetition-input.jsonl", batches)
    rest = partition(study, "opacity-extension-input.jsonl", batches)
    split_ids = [tuple(batch["ids"]) for part in (first, rest) for batch in part[0]]
    require(len(split_ids) == len(set(split_ids)) and set(split_ids) == {tuple(batch["ids"]) for batch in batches.values()},
            "GPT partition plans do not jointly cover the shared prompt manifest.")
    conditions = {}
    for short in GPT:
        parts = [(f"opaque-{short}", *first), (f"opaque-rest-{short}", *rest)] if short != "sol-61" else [
            ("opaque-sol-61", list(batches.values()), None, None)
        ]
        conditions[GPT[short]] = gpt_condition(study, short, cfg, parts, score)

    excluded, deviations, included = {}, {}, defaultdict(list)
    exploratory = defaultdict(list)
    for path in import_paths(study, list(imported_dirs)):
        run, condition = imported_condition(path, exchange, cfg, batches, score, manifest_hash)
        model = run["model"]
        if condition == "paired":
            require(model not in conditions, f"Imported model {model} collides with a native GPT condition.")
            included[model].append(run)
        elif condition == "claude-subagent-deviated":
            deviations[str(path)] = describe(run, cases, cohorts)
            exploratory[model].append(run)
        else:
            excluded[str(path)] = describe(run, cases, cohorts)
    for model, runs in included.items():
        conditions[model] = merge_imports(model, runs)

    comparisons = []
    for anchor in (GPT["luna"], GPT["sol"]):
        for model, right in conditions.items():
            if model == anchor:
                continue
            left = conditions[anchor]
            warnings = sorted(set(left["settings_limitations"] + right["settings_limitations"]))
            comparisons.append({"baseline": anchor, "model": model, "fully_comparable_settings": not warnings,
                                "settings_limitations": warnings, "cohorts": {
                                    name: strict_pairs(left, right, cohorts[name], cases, _interval, _source_cluster, reps, seed)
                                    for name in SUBSETS
                                }})
    return {"spec_version": VERSION, "manifest_sha256": manifest_hash,
            "case_counts": {key: len(ids) for key, ids in cohorts.items()},
            "source_cluster_bootstrap": {"replicates": reps, "seed": seed, "wdi_clusters": 1},
            "conditions": {key: describe(run, cases, cohorts) for key, run in conditions.items()},
            "claude_subagent_deviated_diagnostics_only": deviations,
            "claude_subagent_deviated_by_model": {
                model: {
                    **describe(merged, cases, cohorts),
                    "transport_retry_overlap_cases": len(merged["retried_transport_case_ids"]),
                    "formal_pairing_eligible": False,
                }
                for model, runs in exploratory.items()
                for merged in (merge_imports(model, runs),)
            },
            "excluded_claude_imports_diagnostics_only": excluded, "strict_comparisons": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", "--study-root", type=Path, default=PROJECT / "runs" / "comparison-formal-120")
    parser.add_argument("--exchange", "--exchange-root", type=Path, default=PROJECT.parent / f"{PROJECT.name}-claude-exchange")
    parser.add_argument("--imported-dir", "--import-dir", type=Path, action="append", default=[])
    parser.add_argument("--bootstrap-reps", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=113)
    args = parser.parse_args()
    if args.bootstrap_reps < 2:
        parser.error("--bootstrap-reps must be at least 2.")
    try:
        output = report(args.study.resolve(), args.exchange.resolve(), args.imported_dir, args.bootstrap_reps, args.seed)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
