"""Seal the audited source-product challenge study before model evaluation."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import random
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comparison_bench.__main__ import _reference
from comparison_bench.dataset import load_cases, prompt_for_batch
from comparison_bench.metrics import score
from report_neutral_v3 import MODELS, MODES


CHALLENGE = Path("comparison_bench/data/neutral_v3")
RUNNER = Path("comparison_bench")
SOURCES = ("europe", "international", "north_america")
PRIOR = [Path("comparison_bench/data/validation") / f"{region}.jsonl" for region in (*SOURCES, "wdi")]
PRIOR += [CHALLENGE / f"fresh_{region}.jsonl" for region in SOURCES]
PRIOR += [Path("comparison_bench/data/neutral_holdout/cases.jsonl")]
ANALYSIS = [
    "Joint strict across all 36, with prespecified pairs 6.2 Sol vs Luna and 6.2 Sol vs 6.1 Sol.",
    "On each 12-case verdict stratum, report confusion and count insufficient to invalid as a directional error.",
    "The directional hypothesis comes from a different 36-case pilot. These are new products and questions.",
    "Matched-verdict full vs question-only, on the same items with the same response shape.",
    "Numerics split into calculable answers and exact-target abstentions. Retain format and tool failures.",
    "Pair intervals by source product. Report prompt-batch resampling separately and show discordant counts.",
    "The challenge targets hard examples. Do not pool it with legacy reworded items or WDI template cases.",
]


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def freeze(output, seed):
    if output.exists():
        raise ValueError("Create a new output directory for every freeze.")
    paths = [CHALLENGE / f"challenge_{region}.jsonl" for region in SOURCES]
    cases = load_cases(paths)
    by_product = {}
    previous = load_cases(PRIOR)
    prior_products = {case["family"] for case in previous}
    prior_ids = {case["id"] for case in previous}
    for case in cases:
        cid, product = case["id"], case["family"]
        if product in prior_products or cid in prior_ids:
            raise ValueError(f"A prior product or case appears in the challenge set: {cid}.")
        if not case["question"].startswith("A statistical report proposes the following analysis. ") or not case["question"].endswith(" Does the evidence support the proposed analysis?"):
            raise ValueError(f"Neutral framing differs at {cid}.")
        by_product.setdefault(product, Counter())[case["gold"]["verdict"]] += 1
        reference = _reference(case, "full")
        if not score(case, reference)["strict_pass"]:
            raise ValueError(f"Reference answer fails at {cid}.")
        cite_all = {**reference, "evidence_ids": [e["id"] for e in case["evidence"]]}
        if score(case, cite_all)["strict_pass"]:
            raise ValueError(f"Citing every passage gives credit at {cid}.")
    if len(by_product) != 12 or any(group != {"valid": 1, "invalid": 1, "insufficient": 1} for group in by_product.values()):
        raise ValueError("Expected one case of each label in each of twelve products.")

    random.Random(seed).shuffle(cases)
    batch = 6
    arms = ("joint-full", "verdict-full", "verdict-question-only")
    prompts = {}
    for mode in arms:
        view, verdict_only, _ = MODES[mode]
        prompts[mode] = [
            sha256(prompt_for_batch(cases[i:i + batch], view, opaque_case_ids=True,
                                    verdict_only=verdict_only).encode()).hexdigest()
            for i in range(0, len(cases), batch)
        ]
    code = [RUNNER / name for name in ("dataset.py", "__main__.py", "metrics.py", "models.py", "formula.py", "transport.py")]
    manifest = {
        "version": "scb-v3-challenge-v1",
        "sealed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": {str(path): fingerprint(path) for path in paths},
        "runner_sha256": {str(path): fingerprint(path) for path in code},
        "count": len(cases), "source_products": len(by_product),
        "class_counts": Counter(case["gold"]["verdict"] for case in cases),
        "numeric_calculable": sum(case["gold"].get("numeric_result") is not None for case in cases),
        "case_ids_in_prompt_order": [case["id"] for case in cases],
        "products": by_product,
        "seed": seed, "batch_size": batch, "effort": "low", "workers": 1, "timeout_seconds": 270,
        "prompt_sha256": prompts,
        "conditions": {f"{name}-{mode}": model for name, model in MODELS.items() for mode in arms},
        "inference_adapter": "Codex subscription CLI, opaque case IDs, closed evidence, no tools accepted",
        "retry_policy": "Resume only missing or execution-failed batches; retain failed transport attempts. Count scored-format failures in the original denominator.",
        "analysis": ANALYSIS,
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "freeze.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=2026121306)
    args = parser.parse_args()
    try:
        result = freeze(args.output, args.seed)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps({k: result[k] for k in ("version", "count", "numeric_calculable", "source_products", "class_counts")}, indent=2))
