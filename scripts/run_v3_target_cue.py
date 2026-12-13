"""Freeze, verify or explicitly run the V3 numeric-target cue diagnostic."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
from subprocess import SubprocessError
import sys
from time import perf_counter
import uuid


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from comparison_bench import budget
from comparison_bench.__main__ import _write
from comparison_bench.dataset import VERDICTS, _packet, case_keys, load_cases, prompt_for_batch
from comparison_bench.metrics import summarize
from comparison_bench.models import run_subscription
from report_neutral_v3 import replay_packet


STUDY = PROJECT / "runs" / "comparison-v3-target-cue"
COHORTS = ("challenge", "scale-wave1", "scale-wave2", "scale-wave3")
MODELS = {"sol62": "gpt-6.2-sol", "luna": "gpt-6-luna"}
VERSION = "scb-v3-target-cue-v1"
TARGET_FIELD = "numeric_result_requested"
PROTOCOL = "measurements-v4-opaque-ids-matched-verdict-v3"
SETTINGS = {"backend": "codex", "view": "full", "numeric_mode": "direct", "effort": "low",
            "workers": 1, "timeout_seconds": 270, "batch_size": 6, "local_output_token_cap": None}
ROUNDING = re.compile(r"\b(?:round\w*|decimal\w*|precision|nearest|whole)\b", re.I)


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def check_hashes(root, hashes):
    for name, expected in hashes.items():
        if fingerprint(root / name) != expected:
            raise ValueError(f"Frozen artifact differs: {root / name}.")


def paired_prompts(cases):
    control = prompt_for_batch(cases, "full", "direct", opaque_case_ids=True, verdict_only=True)
    header, payload = control.rsplit("\n\n", 1)
    control_packets = json.loads(payload)
    variants = {key: _packet(case, "full", include_numeric_target=True)
                for key, case in zip(case_keys(cases, opaque=True), cases)}
    if list(control_packets) != list(variants):
        raise ValueError("Variant changes the opaque IDs or ordering.")
    for (key, packet), case in zip(variants.items(), cases):
        unchanged = {field: value for field, value in packet.items() if field != TARGET_FIELD}
        if unchanged != control_packets[key] or packet.get(TARGET_FIELD) != case["numeric_target"]:
            raise ValueError(f"Unexpected change to the statistical packet for {key}.")
    variant = header + "\n\n" + json.dumps(variants, ensure_ascii=False, indent=2) + "\n"
    inserted = re.compile(r'^    "numeric_result_requested": .*,\n', re.MULTILINE)
    recovered, count = inserted.subn("", variant)
    if count != len(cases) or recovered != control:
        raise ValueError("Removing the target lines must restore the exact original UTF-8 request.")
    return control.encode("utf-8"), variant.encode("utf-8")


def source_batches():
    import random

    sources, batches = {}, []
    for cohort in COHORTS:
        directory = PROJECT / "runs" / f"comparison-v3-{cohort}"
        path = directory / "freeze.json"
        frozen = json.loads(path.read_bytes())
        check_hashes(PROJECT, {**frozen["files"], **frozen["runner_sha256"]})
        cases = load_cases([PROJECT / path for path in frozen["files"]])
        if frozen["seed"] is not None:
            random.Random(frozen["seed"]).shuffle(cases)
        if [case["id"] for case in cases] != frozen["case_ids_in_prompt_order"]:
            raise ValueError(f"Case order differs from the original freeze for {cohort}.")
        configs = {}
        for alias, model in MODELS.items():
            config_path = directory / f"{alias}-verdict-full" / "config.json"
            config = json.loads(config_path.read_bytes())
            expected = {**SETTINGS, "model": model, "seed": frozen["seed"], "source_hashes": frozen["files"],
                        "case_ids": frozen["case_ids_in_prompt_order"], "prompt_protocol": PROTOCOL}
            if any(config.get(key) != value for key, value in expected.items()):
                raise ValueError(f"Original model or execution settings differ: {config_path}.")
            configs[alias] = {"path": str(config_path.relative_to(PROJECT)), "sha256": fingerprint(config_path)}
        sources[cohort] = {"freeze_path": str(path.relative_to(PROJECT)), "freeze_sha256": fingerprint(path),
                           "files": frozen["files"], "control_configs": configs}
        for offset in range(0, len(cases), SETTINGS["batch_size"]):
            group = cases[offset:offset + SETTINGS["batch_size"]]
            products = {case["family"] for case in group}
            labels = Counter(case["gold"]["verdict"] for case in group)
            if len(products) != 6 or len(labels) != 3 or any(case.get("numeric_target") is None for case in group):
                continue
            index = offset // SETTINGS["batch_size"]
            before, _ = paired_prompts(group)
            if sha256(before).hexdigest() != frozen["prompt_sha256"]["verdict-full"][index]:
                raise ValueError(f"Control prompt differs from the original freeze for {cohort} batch {index + 1}.")
            cues = Counter((case["gold"]["verdict"], bool(ROUNDING.search(case["numeric_target"]))) for case in group)
            batches.append((cohort, f"{index + 1:03d}", group, products, labels, cues))
    return sources, batches


def choose_batches(candidates):
    ranked = []
    for pack in combinations(candidates, 4):
        if len({batch[0] for batch in pack}) < 3 or len(set.union(*(batch[3] for batch in pack))) < 24:
            continue
        totals = sum((batch[4] for batch in pack), Counter())
        cues = sum((batch[5] for batch in pack), Counter())
        signature = "|".join(f"{batch[0]}/{batch[1]}" for batch in pack).encode("utf-8")
        rank = (sum(abs(totals[label] - 8) for label in VERDICTS),
                sum(max(0, 2 - cues[label, has_cue]) for label in VERDICTS for has_cue in (True, False)),
                abs(sum(cues[label, True] for label in VERDICTS) - 12), sha256(signature).hexdigest())
        ranked.append((rank, pack, totals, cues))
    if not ranked:
        raise ValueError("No eligible four-batch subset was found.")
    best = min(ranked, key=lambda item: item[0])
    return len(ranked), best


def freeze(directory):
    sources, candidates = source_batches()
    eligible_packs, (rank, pack, totals, cues) = choose_batches(candidates)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "prompts").mkdir()
    records, prompt_files = [], {}
    for ordinal, (cohort, original, cases, _, _, _) in enumerate(pack, start=1):
        batch_id = f"{ordinal:03d}"
        arms = {}
        for name, content in zip(("control", "numeric-target"), paired_prompts(cases)):
            path = f"prompts/{batch_id}.{name}.txt"
            (directory / path).write_bytes(content)
            arms[name] = {"path": path, "sha256": sha256(content).hexdigest()}
            prompt_files[path] = arms[name]["sha256"]
        records.append({"batch_id": batch_id, "source_cohort": cohort, "source_batch_id": original,
                        "case_ids_by_position": case_keys(cases, opaque=True), "prompts": arms})
    used_sources = {cohort: sources[cohort] for cohort in dict.fromkeys(batch[0] for batch in pack)}
    runner_names = ("__main__.py", "dataset.py", "metrics.py", "models.py", "transport.py", "budget.py", "formula.py")
    recorded_code = [*(f"comparison_bench/{name}" for name in runner_names),
                     "scripts/report_neutral_v3.py", "scripts/run_v3_target_cue.py"]
    audit = PROJECT / "runs" / "comparison-v3-preparation" / "neutral-leakage-independent.json"
    manifest = {
        "version": VERSION, "sealed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cases": 24, "batches": records, "statistical_products": 24, "source_cohorts": used_sources,
        "runner_sha256": {path: fingerprint(PROJECT / path) for path in recorded_code},
        "prompt_files": prompt_files, "settings": SETTINGS, "control_protocol": PROTOCOL,
        "output_protocol": "The sole field in each answer object is verdict; opaque q01–q06.",
        "analysis": {
            "status": "Post-hoc targeted diagnostic with historical paired controls; exploratory.",
            "target": "Dependence of verdicts on seeing the original numeric_result_requested text alongside unchanged evidence and question.",
            "selection_inputs": "Frozen case records, gold verdicts for balance, target wording for cue stratification and control config metadata. No model responses or scores read during selection.",
            "audit_reference": {"path": str(audit.relative_to(PROJECT)), "sha256": fingerprint(audit)},
            "selection_pool": list(COHORTS), "eligible_original_batches": len(candidates),
            "eligible_packs": eligible_packs, "rank": rank,
            "selection_rule": "Choose four intact six-item original prompts across at least three cohorts and 24 distinct products. Require three labels and a numeric target for each batch/item respectively. Minimize absolute deviation from eight per label, then shortfall from at least two per label × rounding-cue cell, then deviation from 12 total rounding-cue items, then SHA-256 of joined cohort/batch keys.",
            "rounding_regex": ROUNDING.pattern, "gold_label_balance": totals,
            "rounding_cue_by_gold": {label: {"present": cues[label, True], "absent": cues[label, False]} for label in VERDICTS},
            "suggested_outcomes": "Paired verdict changes and accuracy deltas by gold class, plus planned/evaluated counts and transport, parse and tool failures. Four batches do not support a confirmatory inference.",
            "limits": ["The added target can legitimately clarify interpretation, scope or precision. The contrast measures reliance on the text, without distinguishing these uses from editorial cues.",
                       "Target text length and raw-input token count necessarily change. The historical controls and variant are not concurrently randomized and underlying provider routing and sampling cannot be pinned.",
                       "Case and product selection is targeted to pre-existing target-form patterns and balanced on gold labels. This is not a representative sample of all 400 cases."],
        },
        "execution": {"default_matched_model": "sol62", "models": MODELS, "max_calls_per_model": 4,
                      "automatic_retries": 0, "metered_api_calls": 0,
                      "model_exclusion": "6.1 Sol has archived full-verdict settings in challenge but no matched original arm across the selected scale cohorts. Existing joint runs require different outputs."},
    }
    _write(directory / "freeze.json", manifest)
    return manifest


def verify(directory):
    manifest = json.loads((directory / "freeze.json").read_bytes())
    if manifest["version"] != VERSION or manifest["settings"] != SETTINGS:
        raise ValueError("Unexpected diagnostic protocol or model settings.")
    check_hashes(PROJECT, manifest["runner_sha256"])
    check_hashes(directory, manifest["prompt_files"])
    sources, candidates = source_batches()
    _, (rank, pack, _, _) = choose_batches(candidates)
    chosen = {(cohort, original): cases for cohort, original, cases, _, _, _ in pack}
    if (manifest["analysis"]["rank"] != list(rank) or len(manifest["batches"]) != 4
            or list(chosen) != [(record["source_cohort"], record["source_batch_id"]) for record in manifest["batches"]]):
        raise ValueError("Batch selection differs from the registered deterministic rule.")
    for cohort, source in manifest["source_cohorts"].items():
        if source != sources[cohort]:
            raise ValueError(f"Original metadata differs for {cohort}.")
    for record in manifest["batches"]:
        cases = chosen[record["source_cohort"], record["source_batch_id"]]
        if record["case_ids_by_position"] != case_keys(cases, opaque=True):
            raise ValueError(f"Invalid opaque position mapping for {record['batch_id']}.")
        for name, expected in zip(("control", "numeric-target"), paired_prompts(cases)):
            item = record["prompts"][name]
            if (directory / item["path"]).read_bytes() != expected or item["sha256"] != sha256(expected).hexdigest():
                raise ValueError(f"Prompt differs for {record['batch_id']}, {name}.")
    return manifest, chosen


def run(directory, model, cap):
    manifest, chosen = verify(directory)
    if budget.summary(budget.DEFAULT_LEDGER)["subscription_calls_reserved"] + len(chosen) > cap:
        raise ValueError("Four subscription slots are needed under the requested cap.")
    output = directory / "variant" / model
    output.mkdir(parents=True, exist_ok=False)
    model_id = MODELS[model]
    run_id = uuid.uuid4().hex
    _write(output / "config.json", {**SETTINGS, "model": model_id, "run_id": run_id,
                                    "freeze_sha256": fingerprint(directory / "freeze.json"),
                                    "prompt_protocol": PROTOCOL + "-numeric-target-cue", "planned_cases": 24})
    rows = []
    for record in manifest["batches"]:
        batch_id = record["batch_id"]
        cases = chosen[record["source_cohort"], record["source_batch_id"]]
        prompt = (directory / record["prompts"]["numeric-target"]["path"]).read_text(encoding="utf-8")
        call_id = f"{run_id}-{batch_id}"
        started = perf_counter()
        packet = {"call_id": call_id, "cases": [case["id"] for case in cases], "prompt": prompt, "backend": "codex"}
        reserved = False
        try:
            budget.reserve(budget.DEFAULT_LEDGER, call_id, model_id, cap)
            reserved = True
            packet["response"], packet["model_metadata"] = run_subscription(
                prompt, model_id, SETTINGS["timeout_seconds"], SETTINGS["effort"])
        except (OSError, RuntimeError, ValueError, SubprocessError) as exc:
            packet["execution_error"] = f"{type(exc).__name__}: {exc}"
        finally:
            if reserved:
                budget.finish(budget.DEFAULT_LEDGER, call_id, "execution_error" not in packet,
                              packet.get("model_metadata", {}).get("usage") or {})
        packet["elapsed_seconds"] = round(perf_counter() - started, 3)
        packet["rows"] = replay_packet(packet, cases, "full", True)
        rows.extend(packet["rows"])
        _write(output / f"call-{batch_id}.json", packet)
        if "execution_error" in packet:
            break
    report = summarize(rows, manifest["cases"], "question-only")
    _write(output / "summary.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "verify", "run"))
    parser.add_argument("--directory", type=Path, default=STUDY)
    parser.add_argument("--model", choices=MODELS, default="sol62")
    parser.add_argument("--pro-cap", type=int)
    args = parser.parse_args()
    try:
        if args.action == "run":
            if args.pro_cap is None or args.pro_cap <= 0:
                raise ValueError("Running requires an explicit positive --pro-cap.")
            result = run(args.directory, args.model, args.pro_cap)
        else:
            result = freeze(args.directory) if args.action == "freeze" else verify(args.directory)[0]
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
