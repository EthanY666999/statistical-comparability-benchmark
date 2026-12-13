"""Audit independent V3 waves for scope, duplication and reference consistency."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from urllib.parse import parse_qsl, urlsplit


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comparison_bench.__main__ import _reference
from comparison_bench.dataset import load_cases
from comparison_bench.metrics import score
from audit_validation_shortcuts import cross_fitted_predictions, prediction_summary


PREFIX = "A statistical report proposes the following analysis. "
SUFFIX = " Does the evidence support the proposed analysis?"
Q_KEYS = {"dataset", "table", "pid", "sdmx", "series", "cube", "product", "datasetid", "id", "title"}
WS = re.compile(r"\s+")
INITIALISM = re.compile(r"\b(?:[A-Z]\.){2,}")


def normalized_question(text):
    proposal = text.removeprefix(PREFIX).removesuffix(SUFFIX)
    return WS.sub(" ", proposal.casefold().replace("’", "'")).strip(" .?!")


def source_key(url):
    source = urlsplit(url)
    domain = source.hostname.lower().removeprefix("www.")
    params = sorted((k.casefold(), v) for k, v in parse_qsl(source.query) if k.casefold() in Q_KEYS)
    return domain + source.path.rstrip("/") + ("?" + "&".join(f"{key}={value}" for key, value in params) if params else "")


def wording_probe_sensitivity(cases):
    def summarize_probes(values):
        predicted = prediction_summary(values, cross_fitted_predictions(values)) or {}
        return {k: predicted[k]["correct"] for k in ("sentence_openers", "unigrams_and_bigrams") if k in predicted}

    normalized = [
        {**case, "question": INITIALISM.sub(lambda match: match.group().replace(".", ""), case["question"])}
        for case in cases
    ]
    proposals = [
        {**case, "question": case["question"].removeprefix(PREFIX).removesuffix(SUFFIX)}
        for case in normalized
    ]
    return {"merge_initialism_periods": summarize_probes(normalized),
            "remove_fixed_surrounding_sentences": summarize_probes(proposals)}


def audit(cohorts):
    coverage, product_index, link_index, question_index, evidence_index, id_index = (
        {}, defaultdict(list), defaultdict(set), defaultdict(list), defaultdict(set), defaultdict(list)
    )
    for cohort, paths in cohorts.items():
        cases = load_cases(paths)
        labels, products = Counter(), Counter()
        violations, numeric, impossible = [], 0, 0
        for case in cases:
            cid, product, target = case["id"], case["family"], case.get("numeric_target")
            gold = case["gold"]
            labels[gold["verdict"]] += 1
            products[product] += 1
            numeric += gold.get("numeric_result") is not None
            impossible += target is not None and gold.get("numeric_result") is None
            id_index[cid].append(cohort)
            question_index[normalized_question(case["question"])].append((cohort, cid))
            for item in case["evidence"]:
                link_index[source_key(item["url"])].add((cohort, product))
                passage = WS.sub(" ", item["text"].casefold()).strip()
                evidence_index[passage].add((cohort, product))
            if not (case["question"].startswith(PREFIX) and case["question"].endswith(SUFFIX)):
                violations.append({"id": cid, "diagnosis": "inconsistent neutral framing"})
            ref = _reference(case, "full")
            if not score(case, ref)["strict_pass"]:
                violations.append({"id": cid, "diagnosis": "reference fails strict score"})
            if score(case, {**ref, "evidence_ids": [item["id"] for item in case["evidence"]]})["strict_pass"]:
                violations.append({"id": cid, "diagnosis": "cite-all passes strict score"})
        for product in products:
            product_index[product].append(cohort)
        probe = prediction_summary(cases, cross_fitted_predictions(cases))
        coverage[cohort] = {
            "file_sha256": {str(path): sha256(path.read_bytes()).hexdigest() for path in paths},
            "cases": len(cases), "products": dict(sorted(products.items())), "labels": labels,
            "calculable": numeric, "null_targets": impossible, "no_target": len(cases) - numeric - impossible,
            "surface_probe_correct": {name: values["correct"] for name, values in (probe or {}).items()},
            "surface_probe_macro_f1": {name: values["macro_f1_over_present_labels"] for name, values in (probe or {}).items()},
            "surface_probe_sensitivity_correct": wording_probe_sensitivity(cases),
            "violations": violations,
        }
    shared_links = {k: sorted(items) for k, items in link_index.items() if len({product for _, product in items}) > 1}
    shared_passages = {k: sorted(items) for k, items in evidence_index.items() if len({product for _, product in items}) > 1}
    return {
        "cohorts": coverage, "cases": sum(v["cases"] for v in coverage.values()), "source_products": len(product_index),
        "repeated_source_products": {k: v for k, v in product_index.items() if len(v) > 1},
        "repeated_case_ids": {k: v for k, v in id_index.items() if len(v) > 1},
        "repeated_normalized_proposals": [v for v in question_index.values() if len(v) > 1],
        "cross_product_source_review": shared_links,
        "cross_product_verbatim_evidence_review": shared_passages,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", nargs="+", action="append", metavar=("NAME", "FILE"), required=True)
    args = parser.parse_args()
    try:
        cohorts = {name: [Path(path) for path in values] for name, *values in args.cohort}
        if len(cohorts) != len(args.cohort) or any(not paths for paths in cohorts.values()):
            raise ValueError("Cohort names must be unique and paired with one or more case files.")
        result = audit(cohorts)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    if (any(v["violations"] for v in result["cohorts"].values()) or result["repeated_case_ids"]
            or result["repeated_normalized_proposals"] or result["repeated_source_products"]):
        raise SystemExit(1)
