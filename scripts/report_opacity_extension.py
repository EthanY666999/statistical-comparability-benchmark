"""Audit and score the original 20 batches with positional case keys."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from report_validation_repetition import (
    MODELS, completed_run, digest, failure_counts, has_score, load_selected,
    opaque_prompt, pair_record, prompt_digest, ranking_record, read_json, require,
    score_field, verify_condition, verify_opacity, verify_plan, verify_subset_config,
)


def cluster_interval(selection, left, right, metric):
    from comparison_bench.study import _interval, _source_cluster

    groups = defaultdict(list)
    for case_id in selection:
        a, b = left.get(case_id), right.get(case_id)
        if has_score(a) and has_score(b):
            groups[_source_cluster(a["family"])].append(
                int(score_field(b, metric)) - int(score_field(a, metric))
            )
    return _interval(groups, 5000, 113)


def report(study, verify_only):
    plan, cases, selected, pairs = verify_plan(study)
    arms, settings, selected_hashes = verify_opacity(study, plan, cases, selected, pairs)
    freeze = read_json(study / "freeze.json")
    from comparison_bench.dataset import load_cases, prompt_for_batch

    size = freeze["batch_size"]
    order = pairs["luna"][2]["case_ids"]
    all_batches = [order[i:i + size] for i in range(0, len(order), size)]
    positions = plan["batch_positions_zero_indexed"]
    remaining_positions = [i for i in range(len(all_batches)) if i not in positions]
    saved_extension = read_json(study / "opacity-extension-plan.json")
    require([batch["original_position"] for batch in saved_extension] == remaining_positions,
            "The opacity extension is not the complement of the selected batches.")
    extension_batches = [all_batches[index] for index in remaining_positions]
    require([batch["case_ids"] for batch in saved_extension] == extension_batches,
            "The opacity extension changes the original batch composition or order.")
    rest_ids = [cid for batch in extension_batches for cid in batch]
    extension_input = study / "opacity-extension-input.jsonl"
    require(load_cases([extension_input]) == [cases[cid] for cid in rest_ids],
            "The extension input differs from the frozen packets or planned order.")
    input_hash = digest(extension_input.read_bytes())
    by_model = {}
    checked = {}
    for model, phases in arms.items():
        original, original_cfg = phases["named_original"]
        first, first_cfg = phases["opaque"]
        rest = study / f"opaque-rest-{model}"
        rest_cfg = read_json(rest / "config.json")
        verify_condition(rest, rest_cfg, original.name, freeze)
        verify_subset_config(rest, rest_cfg, rest_ids, extension_input, input_hash, len(extension_batches))
        for key in ("timeout_seconds", "local_output_token_cap", "prompt_protocol"):
            require(rest_cfg[key] == first_cfg[key], f"{rest.name} uses a different {key}.")
        settings[model]["opaque_extension"] = {key: rest_cfg[key] for key in settings[model]["opaque"]}
        view = original_cfg["view"]
        metric = "verdict" if view == "question-only" else "strict"
        named = [prompt_for_batch([cases[cid] for cid in batch], view) for batch in all_batches]
        expected = [prompt_digest(opaque_prompt(named[i], all_batches[i])) for i in remaining_positions]
        require(expected == [batch["prompt_sha256"][view] for batch in saved_extension],
                f"{view} prompt hashes differ from the fixed extension.")
        if verify_only:
            continue
        runs = (
            (original, original_cfg, all_batches, [prompt_digest(p) for p in named]),
            (first, first_cfg, selected, selected_hashes[view]["opaque"]),
            (rest, rest_cfg, extension_batches, expected),
        )
        recovered = []
        for path, config, batches, hashes in runs:
            with completed_run(path) as ready:
                require(ready, f"{path.name} lacks a completed run.")
                rows, count = load_selected(path, config, range(len(batches)), batches, hashes, cases, metric)
            recovered.append(rows)
            checked[path.name] = count
        original_rows, first_rows, rest_rows = recovered
        require(not (first_rows.keys() & rest_rows.keys()), f"Repeated opaque scores for {model}.")
        by_model[model] = (original_rows, {**first_rows, **rest_rows})
    output = {
        "configuration_verified": True,
        "original_batches": len(all_batches),
        "extension_batches": len(extension_batches),
        "settings": settings,
        "prompts_verified": checked,
    }
    if verify_only:
        return output

    def report_cohort(ids):
        named = {m: by_model[m][0] for m in by_model}
        opaque = {m: by_model[m][1] for m in by_model}
        comparisons = {}
        for phase, arms in (("named", named), ("opaque", opaque)):
            comparisons[phase] = {}
            for left, right, metric in (
                ("luna", "sol", "strict"), ("luna", "terra", "strict"),
                ("terra", "sol", "strict"), ("luna-question-only", "luna", "verdict"),
            ):
                paired = pair_record(ids, arms[left], arms[right], metric, "left", "right")
                paired["cluster_95_interval"] = cluster_interval(ids, arms[left], arms[right], metric)
                comparisons[phase][f"{right}_minus_{left}"] = paired
        return {
            "planned_cases": len(ids),
            "ranked_strict": ranking_record(ids, {m: by_model[m] for m in MODELS}, ("named", "opaque")),
            "direct_named_vs_opaque": {
                m: pair_record(ids, *by_model[m], "strict", "named", "opaque") for m in MODELS
            },
            "question_only_named_vs_opaque": pair_record(
                ids, *by_model["luna-question-only"], "verdict", "named", "opaque"
            ),
            "opaque_condition_coverage": {m: failure_counts(ids, rows) for m, rows in opaque.items()},
            "matched_model_and_evidence_pairs": comparisons,
        }

    output["outcomes"] = {
        "authored": report_cohort([cid for cid in order if not cid.startswith("wdi-")]),
        "wdi": report_cohort([cid for cid in order if cid.startswith("wdi-")]),
        "authored_extension_only": report_cohort([cid for cid in rest_ids if not cid.startswith("wdi-")]),
    }
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    try:
        print(json.dumps(report(args.study.resolve(), args.verify_only), indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
