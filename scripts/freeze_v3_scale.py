"""Seal independently reviewed V3 candidates in product-disjoint prompt batches."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import random
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comparison_bench.dataset import load_cases, prompt_for_batch
from audit_v3_corpus import audit, source_key
from freeze_v3_challenge import CHALLENGE, PRIOR, RUNNER, SOURCES, fingerprint
from report_neutral_v3 import MODELS, MODES


def interleave(cases, size, seed):
    strata = defaultdict(list)
    for case in cases:
        strata[case["family"]].append(case)
    groups = list(strata.values())
    rng = random.Random(seed)
    rng.shuffle(groups)
    full, remainder = divmod(len(cases), size)
    capacities = [size] * full + ([remainder] if remainder else [])
    bins = [[] for _ in capacities]
    if max(map(len, groups)) > len(bins):
        raise ValueError("A product has too many cases for unique product placement in each prompt.")
    if remainder:
        # Spread each product across the bins with the largest remaining capacity.
        indexed_bins = list(zip(capacities, bins))
        for group in sorted(groups, key=len, reverse=True):
            rng.shuffle(group)
            rng.shuffle(indexed_bins)
            indexed_bins.sort(key=lambda row: row[0] - len(row[1]), reverse=True)
            for (capacity, batch), case in zip(indexed_bins, group):
                if len(batch) >= capacity:
                    raise ValueError("The intended product-disjoint batch arrangement is infeasible.")
                batch.append(case)
    else:
        for group in groups:
            rng.shuffle(group)
            rng.shuffle(bins)
            bins.sort(key=len)
            for batch, case in zip(bins, group):
                batch.append(case)
    bins.sort(key=len, reverse=True)
    for batch in bins:
        rng.shuffle(batch)
    ordered = [case for batch in bins for case in batch]
    if any(len(batch) != size for batch in bins[:-1]) or len(bins[-1]) > size:
        raise ValueError("Choose a cohort length divisible by the prompt batch size.")
    return ordered


def freeze(inputs, output, seed, review_notes, version, extra_prior=(), analysis_plan=None):
    if output.exists():
        raise ValueError("Create a new output directory for every freeze.")
    cases = load_cases(inputs)
    known = set(PRIOR).union(extra_prior)
    archives = Path("runs")
    legacy = set(archives.glob("comparison-dev-*.jsonl"))
    legacy.update((archives / "comparison-next-candidates").glob("series_*.jsonl"))
    legacy.update((archives / "comparison-luna-next-candidates/source_snapshot").glob("series_*.jsonl"))
    for path in RUNNER.joinpath("data").rglob("*.jsonl"):
        if path.parent.name in ("anchored", "measurements", "formal_v2") or path.parent == RUNNER / "data" and path.name.startswith("pilot_"):
            known.add(path)
    known.update(CHALLENGE / f"challenge_{region}.jsonl" for region in SOURCES)
    used = [case for path in sorted(known) for case in load_cases([path])]
    prior_ids, prior_families = ({case[key] for case in used} for key in ("id", "family"))
    for case in cases:
        if case["id"] in prior_ids or case["family"] in prior_families:
            raise ValueError(f"Previously used case or source product in {case['id']}.")
    legacy_cases = [case for path in sorted(legacy) for case in load_cases([path])]
    by_legacy_link = {source_key(e["url"]): case["id"] for case in legacy_cases for e in case["evidence"]}
    for case in cases:
        for excerpt in case["evidence"]:
            previous = by_legacy_link.get(source_key(excerpt["url"]))
            if previous:
                raise ValueError(f"Previously used development source in {case['id']}: {previous}.")
    checks = audit({"candidate": inputs})
    if checks["repeated_normalized_proposals"] or checks["cohorts"]["candidate"]["violations"]:
        raise ValueError("The candidate failed the structure, strict-reference or evidence control audit.")
    if len(review_notes) < 3 or any(not note.is_file() for note in review_notes):
        raise ValueError("Record the independent technical review notes before sealing the cohort.")

    batch = 6
    cases = interleave(cases, batch, seed)
    dataset = output / "evaluation-order.jsonl"
    serialized = "".join(json.dumps(case, ensure_ascii=False, separators=(",", ":")) + "\n" for case in cases)
    modes = ("joint-full", "verdict-full", "verdict-question-only")
    conditions = {f"{model}-{mode}": provider for model, provider in MODELS.items()
                  for mode in modes if model != "sol61" or mode == "joint-full"}
    code = [RUNNER / name for name in ("dataset.py", "__main__.py", "metrics.py", "models.py", "formula.py", "transport.py")]
    prompt_hashes = {}
    for mode in modes:
        view, verdict_only, _ = MODES[mode]
        prompt_hashes[mode] = [
            sha256(prompt_for_batch(cases[i:i + batch], view, opaque_case_ids=True,
                                    verdict_only=verdict_only).encode()).hexdigest()
            for i in range(0, len(cases), batch)
        ]
    manifest = {
        "version": version,
        "sealed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": {str(dataset): sha256(serialized.encode()).hexdigest()},
        "candidate_file_sha256": {str(path): fingerprint(path) for path in inputs},
        "legacy_development_inputs_sha256": {str(path): fingerprint(path) for path in sorted(legacy)},
        "review_note_sha256": {str(path): fingerprint(path) for path in review_notes},
        "runner_sha256": {str(path): fingerprint(path) for path in code},
        "count": len(cases), "source_products": len({case["family"] for case in cases}),
        "class_counts": Counter(case["gold"]["verdict"] for case in cases),
        "ordering": "Product-spread seeded balancing, then shuffled prompt order and slots. No product repeats within one batch.",
        "order_seed": seed, "case_ids_in_prompt_order": [case["id"] for case in cases],
        "seed": None, "batch_size": batch, "effort": "low", "workers": 1, "timeout_seconds": 270,
        "prompt_sha256": prompt_hashes, "conditions": conditions,
        "analysis": [
            "Prespecified joint strict contrast of 6.2 Sol vs Luna, with 6.2 Sol vs 6.1 Sol secondary.",
            "Report the sample class mix, per-label recall, macro F1, and insufficient to invalid counts by model.",
            "Evidence effect from identical verdict-only response tasks with full packet versus question only for Luna and 6.2 Sol.",
            "Report qualified verdict, strict and evidence scores, calculable and null outcomes, and failures by input stratum.",
            "Keep previous experimental cohorts outside this denominator. Resample products and prompt batches separately.",
        ],
    }
    if analysis_plan is not None:
        manifest["prespecified_analysis_sha256"] = {str(analysis_plan): fingerprint(analysis_plan)}
    output.mkdir(parents=True, exist_ok=False)
    dataset.write_text(serialized, encoding="utf-8")
    (output / "freeze.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {key: manifest[key] for key in ("version", "count", "source_products", "class_counts")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--order-seed", type=int, default=2026121309)
    parser.add_argument("--cross-review", nargs="+", type=Path, required=True)
    parser.add_argument("--version", default="scb-v3-scale-wave1-v1")
    parser.add_argument("--prior-data", nargs="+", type=Path, default=[])
    parser.add_argument("--analysis-plan", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(freeze(args.data, args.output, args.order_seed, args.cross_review,
                                args.version, args.prior_data, args.analysis_plan), indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
