"""Seal and replay a fixed same-prompt GPT repeat subset without invoking any model."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import shlex
import shutil
import sys
from tempfile import mkdtemp

sys.dont_write_bytecode = True

from verify_v3_frozen_inputs import COHORTS, INDEX_SHA256, PROJECT, frozen_cases, verify as verify_inputs
from comparison_bench.dataset import load_cases, prompt_for_batch
from report_neutral_v3 import read_idle_run, replay_packet, verify_configuration, verify_records
from report_v3_direct_coverage import answer_row, cohort_context, gpt_coverage
from report_v3_direct_pairs import correct, has_response, valid_format


SALT = "scb-v3-direct-same-prompt-repeat-v1"
OUTPUT = PROJECT / "runs/comparison-v3-direct-repeat"
EXCHANGE = PROJECT.with_name(PROJECT.name + "-claude-exchange")
MODELS = {"sol61": "gpt-6.1-sol", "sol62": "gpt-6.2-sol"}
SIZE, CALLS, TIMEOUT = 6, 12, 270
SETTINGS = {"backend": "codex", "view": "full", "numeric_mode": "direct", "effort": "low",
            "timeout_seconds": TIMEOUT, "workers": 1, "batch_size": SIZE, "seed": None,
            "prompt_protocol": "measurements-v4-opaque-ids", "local_output_token_cap": None}
INPUT = "selected-evaluation-order.jsonl"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def select_batches(manifest):
    eligible = [batch for batch in manifest["batches"] if len(batch["visible_case_ids"]) == SIZE]
    require(len(eligible) >= 2, "Each source cohort needs at least two intact batches.")

    def rank(batch):
        key = SALT + "\x00" + batch["prompt_sha256"]
        return digest(key.encode("ascii")), batch["batch_id"]

    return sorted(sorted(eligible, key=rank)[:2], key=lambda batch: batch["batch_id"])


def design():
    verified, study_inputs, public_inputs = verify_inputs()
    source_cohorts, planned, ordered_cases = {}, [], []
    for name, (freeze_name, _, _) in COHORTS.items():
        study = Path("runs") / f"comparison-v3-{name}"
        frozen = json.loads(study_inputs[study / freeze_name])
        # The canonical spec name derives from the pinned shape, independently of a restored worktree.
        public_name = f"scb-v3-{name}-{verified[name]['cases']}-opaque-direct"
        spec = Path("spec") / public_name
        manifest = json.loads(public_inputs[spec / "manifest.json"])
        mapping_key = study / "exchange-mappings" / f"{public_name}.json"
        exact_cases = frozen_cases(frozen, PROJECT, study_inputs)
        by_id = {case["id"]: case for case in exact_cases}
        private = {batch["batch_id"]: batch for batch in json.loads(study_inputs[mapping_key])["batches"]}
        public_settings = manifest["model_settings"]
        require(all(public_settings[key] == value for key, value in (
                    ("batch_size", SIZE), ("timeout_seconds", TIMEOUT), ("reasoning_effort_requested", "low"))),
                f"{name}: repeat settings differ from the original.")
        source_cohorts[name] = {"spec_version": public_name,
                                "freeze_sha256": verified[name]["freeze_sha256"],
                                "manifest_sha256": verified[name]["manifest_sha256"],
                                "private_mapping_sha256": verified[name]["private_mapping_sha256"],
                                "data_sha256": frozen["files"]}
        for batch in select_batches(manifest):
            source_id = batch["batch_id"]
            original = private[source_id]
            chunk = [by_id[case_id] for case_id in original["case_ids"]]
            expected = public_inputs[spec / batch["prompt_path"]]
            regenerated = prompt_for_batch(chunk, "full", "direct", opaque_case_ids=True).encode("utf-8")
            require(regenerated == expected and digest(regenerated) == batch["prompt_sha256"],
                    f"{name}/{source_id}: selected prompt differs from its frozen bytes.")
            planned.append({"repeat_batch_id": f"{len(planned) + 1:03d}", "source_cohort": name,
                            "source_batch_id": source_id, "case_ids": original["case_ids"],
                            "visible_case_ids": original["visible_case_ids"], "prompt_sha256": batch["prompt_sha256"]})
            ordered_cases.extend(chunk)

    ids = [case["id"] for case in ordered_cases]
    require(len(planned) == CALLS and len(ids) == len(set(ids)) == CALLS * SIZE,
            "The repeat plan must contain 12 intact batches and 72 distinct cases.")
    selection = "".join(
        json.dumps(case, ensure_ascii=False, separators=(",", ":")) + "\n" for case in ordered_cases
    ).encode("utf-8")
    plan = {
        "version": SALT, "purpose": "Exploratory repeatability diagnostic following the primary evaluation.",
        "selection_rule": "Rank intact eligible batches within each cohort by SHA-256(salt + NUL + original prompt SHA-256), "
                          "break ties by source batch ID, and keep two. Present them in the original order within each cohort.",
        "input_index_sha256": INDEX_SHA256,
        "source_cohorts": source_cohorts, "settings": SETTINGS, "models": MODELS,
        "planned_calls_per_model": CALLS, "planned_cases_per_model": len(ids), "no_retry_in_launch_commands": True,
        "input_file": INPUT, "input_sha256": digest(selection), "case_ids_in_prompt_order": ids, "batches": planned,
    }
    return plan, selection


def prepare(output, plan, selection):
    if output.exists():
        verify_output(output, plan, selection)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(mkdtemp(prefix=".v3-direct-repeat-", dir=output.parent))
    try:
        (stage / "freeze.json").write_bytes(encode(plan))
        (stage / INPUT).write_bytes(selection)
        verify_output(stage, plan, selection)
        stage.rename(output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def verify_output(output, plan, selection):
    require((output / "freeze.json").read_bytes() == encode(plan)
            and (output / INPUT).read_bytes() == selection, "The retained repeat inputs differ from the sealed plan.")
    cases = load_cases([output / INPUT])
    require([case["id"] for case in cases] == plan["case_ids_in_prompt_order"], "Main-loader case order differs.")
    for i, batch in enumerate(plan["batches"]):
        group = cases[i * SIZE:(i + 1) * SIZE]
        raw = prompt_for_batch(group, "full", "direct", opaque_case_ids=True).encode("utf-8")
        require(digest(raw) == batch["prompt_sha256"], f"Main CLI input changes prompt {batch['repeat_batch_id']}.")
    return cases


def commands(output, cap):
    require(type(cap) is int and cap > 0, "Supply the authorized total project --pro-cap to print launch commands.")
    result = {}
    for alias, model in MODELS.items():
        args = ["python3", "-B", "-m", "comparison_bench", "run", "--data", str(output / INPUT),
                "--backend", "codex", "--output", str(output / alias), "--model", model, "--view", "full",
                "--numeric-mode", "direct", "--opaque-case-ids", "--batch-size", str(SIZE), "--workers", "1",
                "--effort", "low", "--timeout", str(TIMEOUT), "--max-calls", str(CALLS), "--pro-cap", str(cap)]
        result[model] = {"argv": args, "shell": shlex.join(args)}
    return result


def first_observations(plan, exchange):
    observations = {alias: {} for alias in MODELS}
    ids = set(plan["case_ids_in_prompt_order"])
    for name, source in plan["source_cohorts"].items():
        cohort = cohort_context(name, exchange)
        mapping = cohort.directory / "exchange-mappings" / f"{cohort.version}.json"
        require(cohort.version == source["spec_version"] and cohort.manifest_hash == source["manifest_sha256"]
                and cohort.freeze_hash == source["freeze_sha256"]
                and digest(mapping.read_bytes()) == source["private_mapping_sha256"],
                f"{name}: original source registration differs.")
        for alias, model in MODELS.items():
            original = gpt_coverage(cohort, alias, model)
            observations[alias].update((case_id, observation) for case_id, observation in original.rows.items()
                                       if case_id in ids)
    return observations


def repeat_observations(output, plan, cases, alias):
    path = output / alias
    if not (path / "config.json").is_file():
        require(not list(path.glob("call-*.json")), f"{path}: calls lack a main CLI configuration.")
        return {}, {}
    config = json.loads((path / "config.json").read_bytes())
    archived_sources = config["source_hashes"]
    require(len(archived_sources) == 1, f"{path}: the repeat must use exactly one frozen input file.")
    sources = {str((PROJECT / name).resolve()): digest for name, digest in archived_sources.items()}
    verify_configuration({**config, "source_hashes": sources},
                         {str((output / INPUT).resolve()): plan["input_sha256"]}, cases, MODELS[alias], None,
                         "joint-full", SETTINGS["effort"], SIZE)
    require(all(config.get(key) == value for key, value in SETTINGS.items())
            and config["expected_batches"] == CALLS and isinstance(config["run_id"], str) and config["run_id"],
            f"{path}: archived main CLI settings differ.")
    require(not list((path / "transport-history").glob("*.json")), f"{path}: unexpected repeat attempts.")
    batches = {item["repeat_batch_id"]: item for item in plan["batches"]}
    records, rows, fingerprints = {}, {}, {}
    with read_idle_run(path) as idle:
        for file in sorted(path.glob("call-*.json")):
            batch_id = file.stem.removeprefix("call-")
            require(batch_id in batches, f"{file}: outside the 12-call repeat scope.")
            expected = batches[batch_id]
            raw = file.read_bytes()
            packet = json.loads(raw)
            offset = (int(batch_id) - 1) * SIZE
            group = cases[offset:offset + SIZE]
            metadata = packet.get("model_metadata", {})
            require(digest(packet["prompt"].encode("utf-8")) == expected["prompt_sha256"]
                    and packet["cases"] == expected["case_ids"] and packet.get("backend") == "codex"
                    and packet["call_id"] == f"{config['run_id']}-{batch_id}"
                    and (packet.get("execution_error") or
                         (metadata.get("model"), metadata.get("effort")) == (MODELS[alias], SETTINGS["effort"])),
                    f"{file}: repeat request, model or call identity differs.")
            rebuilt = replay_packet(packet, group, "full", False)
            require(rebuilt == packet["rows"], f"{file}: repeat scoring does not replay.")
            returned = isinstance(packet.get("response"), str)
            for row in rebuilt:
                require(row["id"] not in rows, f"{file}: duplicate repeat case.")
                rows[row["id"]] = answer_row(row, returned, returned and bool(packet["response"].strip()))
                records[row["id"]] = row
            fingerprints[batch_id] = digest(raw)
        if idle:
            count = verify_records(path, cases, records, "joint-full", SIZE,
                                   [item["prompt_sha256"] for item in plan["batches"]],
                                   model=MODELS[alias], effort=SETTINGS["effort"])
            require(count == len(fingerprints), f"{path}: repeat archive inventory changed during replay.")
    return rows, fingerprints


def paired_records(cases, original, repeated):
    return [(case, original[case["id"]], repeated[case["id"]]) for case in cases
            if case["id"] in original and case["id"] in repeated
            and has_response(original[case["id"]]) and has_response(repeated[case["id"]])]


def prediction(item):
    return item.grade["predicted_verdict"] if valid_format(item) else "unparsed_or_malformed"


def within_model(cases, original, repeated):
    matched = paired_records(cases, original, repeated)
    outcomes = ("neither_passes", "repeat_only", "original_only", "both_pass")
    table = Counter(dict.fromkeys(outcomes, 0))
    qualified = exact = 0
    insufficient = defaultdict(Counter)
    for case, first, repeat in matched:
        table[outcomes[2 * correct(first, "strict") + correct(repeat, "strict")]] += 1
        first_verdict, repeat_verdict = prediction(first), prediction(repeat)
        qualified += valid_format(first) and valid_format(repeat)
        exact += valid_format(first) and valid_format(repeat) and first_verdict == repeat_verdict
        if case["gold"]["verdict"] == "insufficient":
            insufficient[first_verdict][repeat_verdict] += 1
    n = len(matched)
    gold_insufficient = sum(case["gold"]["verdict"] == "insufficient" for case in cases)
    jointly_insufficient = sum(sum(row.values()) for row in insufficient.values())
    return {
        "planned": len(cases), "joint_returned": n,
        "status": "complete" if n == len(cases) else "partial" if n else "no_joint_returns",
        "original_states": dict(Counter(original[case["id"]].state if case["id"] in original else "unsubmitted"
                                        for case in cases)),
        "repeat_states": dict(Counter(repeated[case["id"]].state if case["id"] in repeated else "unsubmitted"
                                      for case in cases)),
        "both_verdicts_well_formed": qualified, "exact_verdict_matches": exact,
        "exact_verdict_agreement_joint_returns": exact / n if n else None,
        "exact_verdict_agreement_well_formed": exact / qualified if qualified else None,
        "strict_matches": table["both_pass"] + table["neither_passes"],
        "strict_agreement_joint_returns": (table["both_pass"] + table["neither_passes"]) / n if n else None,
        "strict_contingency": dict(table),
        "gold_insufficient": {"planned": gold_insufficient, "joint_returned": jointly_insufficient,
                              "both_invalid": insufficient["invalid"]["invalid"],
                              "original_invalid": sum(insufficient["invalid"].values()),
                              "repeat_invalid": sum(row["invalid"] for row in insufficient.values()),
                              "original_rows_repeat_columns": {key: dict(value) for key, value in insufficient.items()}},
    }


def between_models(cases, original, repeat):
    jointly = [case["id"] for case in cases if all(case["id"] in rows and has_response(rows[case["id"]])
              for arm in (original, repeat) for rows in arm.values())]
    n = len(jointly)
    result = {"planned": len(cases), "four_way_joint_returned": n}
    for metric in ("strict", "verdict"):
        counts = [{alias: sum(correct(rows[cid], metric) for cid in jointly)
                   for alias, rows in arm.items()} for arm in (original, repeat)]
        first, later = [value["sol62"] - value["sol61"] for value in counts]
        result[metric] = {"original_successes": counts[0], "repeat_successes": counts[1],
                          "original_sol62_minus_sol61": first / n if n else None,
                          "repeat_sol62_minus_sol61": later / n if n else None,
                          "change_in_gap": (later - first) / n if n else None}
    return result


def replay(output, plan, cases, exchange):
    original = first_observations(plan, exchange)
    repeated, hashes = {}, {}
    for alias in MODELS:
        repeated[alias], hashes[alias] = repeat_observations(output, plan, cases, alias)
    scopes = {"pooled": cases}
    for name in COHORTS:
        ids = {cid for batch in plan["batches"] if batch["source_cohort"] == name for cid in batch["case_ids"]}
        scopes[name] = [case for case in cases if case["id"] in ids]
    return {
        "repeat_freeze_sha256": digest(encode(plan)), "repeat_archives_sha256": hashes,
        "scope": "Exploratory repeatability on fixed batches, selected without original answer or score inputs.",
        "results": {
            name: {"models": {alias: within_model(group, original[alias], repeated[alias]) for alias in MODELS},
                   "sol62_vs_sol61_first_and_repeat": between_models(group, original, repeated)}
            for name, group in scopes.items()
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify", "commands", "replay"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--exchange", type=Path, default=EXCHANGE, help="Read-only archive root for replay.")
    parser.add_argument("--pro-cap", type=int, help="Authorized project subscription limit for command printing.")
    args = parser.parse_args(argv)
    try:
        output = args.output.resolve()
        plan, selection = design()
        if args.action == "prepare":
            prepare(output, plan, selection)
        cases = verify_output(output, plan, selection)
        summary = {"directory": str(output), "repeat_freeze_sha256": digest(encode(plan)),
                   "selected_input_sha256": plan["input_sha256"], "planned_cases_per_model": len(cases),
                   "planned_calls_per_model": CALLS, "selected_source_batches": [
                       [batch["source_cohort"], batch["source_batch_id"]] for batch in plan["batches"]
                   ]}
        if args.action == "commands":
            summary["launch_commands"] = commands(output, args.pro_cap)
        elif args.action == "replay":
            summary = replay(output, plan, cases, args.exchange.resolve())
        print(encode(summary).decode("utf-8"), end="")
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
