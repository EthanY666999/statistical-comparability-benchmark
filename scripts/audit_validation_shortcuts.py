"""Audit surface cues and direct answer matches without running an evaluated model.

The lexical classifiers are descriptive probes fitted on labeled cases from the
same cohort, with one source-product family held out at a time. In the WDI
cohort the held-out family is a template and all folds share one provider.
Accuracy can reflect legitimate statistical cues as well as editorial choices.
The identifier-only probe uses case keys visible in batched prompts. Weak
accuracy does not rule out shortcuts a stronger system could learn.

Number matches ignore units, time, and meaning. They flag cases to inspect and
do not establish that an answer was copied or that a distractor is sufficient.
The cite-all control is supplied gold verdicts, repairs, and values. Its outcome
checks annotation geometry and the scorer rather than passage understanding.
"""

import argparse
from collections import Counter
from decimal import Decimal
import json
from math import log
from pathlib import Path
import re
import sys


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from comparison_bench.dataset import VERDICTS, load_cases
from comparison_bench.metrics import score


VALIDATION = PROJECT / "comparison_bench" / "data" / "validation"
NUMBER = re.compile(r"(?<![\w.])[+\-−]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?!\d|\.\d)")
TOKEN = re.compile(r"[a-z]+|\d+(?:[.,]\d+)*")
SENTENCE_END = re.compile(r"(?<!\d)[.!?]|(?<=\d)[.!?](?!\d)")


def words(text):
    return ["<number>" if token[0].isdigit() else token for token in TOKEN.findall(text.casefold())]


def lexical_features(question):
    return unigram_bigram_features(words(question))


def unigram_bigram_features(tokens):
    return set(tokens).union(" ".join(pair) for pair in zip(tokens, tokens[1:]))


def opener_features(question):
    # Keep each sentence's opening four tokens and their positions. This makes
    # the probe especially sensitive to recurring forms of the proposed claim.
    return {
        f"{position}:{length}:{' '.join(tokens[:length])}"
        for position, sentence in enumerate(SENTENCE_END.split(question))
        if (tokens := words(sentence))
        for length in range(1, min(len(tokens), 4) + 1)
    }


def _majority(priors):
    return max(VERDICTS, key=priors.__getitem__)


def _naive_bayes(train, test, features):
    priors = Counter(case["gold"]["verdict"] for case in train)
    counts = {label: Counter() for label in VERDICTS}
    for case in train:
        counts[case["gold"]["verdict"]].update(features[case["id"]])
    vocabulary = set().union(*(counts[label] for label in VERDICTS))
    observed = features[test["id"]] & vocabulary
    if not observed:
        return _majority(priors)

    def log_score(label):
        label_counts = counts[label]
        denominator = sum(label_counts.values()) + len(vocabulary)
        return log(priors[label] + 1) + sum(
            log((label_counts[term] + 1) / denominator) for term in sorted(observed)
        )

    return max(counts, key=log_score)


def cross_fitted_predictions(cases):
    families = {case["family"] for case in cases}
    if len(families) < 2:
        return {}
    opener = {case["id"]: opener_features(case["question"]) for case in cases}
    lexical = {case["id"]: lexical_features(case["question"]) for case in cases}
    identifiers = {
        case["id"]: unigram_bigram_features(TOKEN.findall(case["id"].casefold())) for case in cases
    }
    predicted = {}
    for family in sorted(families):
        train = [case for case in cases if case["family"] != family]
        priors = Counter(case["gold"]["verdict"] for case in train)
        for case in cases:
            if case["family"] == family:
                predicted[case["id"]] = {
                    "majority": _majority(priors),
                    "case_identifier_only": _naive_bayes(train, case, identifiers),
                    "sentence_openers": _naive_bayes(train, case, opener),
                    "unigrams_and_bigrams": _naive_bayes(train, case, lexical),
                }
    return predicted


def prediction_summary(cases, predictions):
    if not predictions:
        return None
    output = {}
    for method in next(iter(predictions.values())):
        pairs = Counter((case["gold"]["verdict"], predictions[case["id"]][method]) for case in cases)
        supported_labels = {gold for gold, _ in pairs}
        f1 = []
        for label in sorted(supported_labels):
            tp = pairs[label, label]
            total = sum(count for pair, count in pairs.items() if pair[0] == label)
            predicted = sum(count for pair, count in pairs.items() if pair[1] == label)
            f1.append(2 * tp / (total + predicted))
        correct = sum(pairs[label, label] for label in VERDICTS)
        output[method] = {
            "correct": correct,
            "accuracy": correct / len(cases),
            "macro_f1_over_present_labels": sum(f1) / len(f1),
            "confusion": {
                gold: {label: pairs[gold, label] for label in VERDICTS} for gold in VERDICTS
            },
        }
    return output


def _value_match(text, wanted):
    return any(
        Decimal(match.group().replace(",", "").replace("−", "-")) == wanted
        for match in NUMBER.finditer(text)
    )


def direct_matches(cases):
    calculable = 0
    questions = []
    non_gold_evidence = {}
    for case in cases:
        gold = case["gold"]
        if gold.get("numeric_result") is None:
            continue
        calculable += 1
        wanted = Decimal(gold["numeric_result"]["value"])
        if _value_match(case["question"], wanted):
            questions.append(case["id"])
        allowed = set(gold.get("optional_evidence_ids", [])).union(*gold["required_evidence_groups"])
        matches = {
            item["id"] for item in case["evidence"]
            if item["id"] not in allowed and _value_match(item["text"], wanted)
        }
        matches.update(
            item["evidence_id"] for item in case.get("measurements", [])
            if item["evidence_id"] not in allowed and Decimal(item["value"]) == wanted
        )
        if matches:
            non_gold_evidence[case["id"]] = sorted(matches)
    return {
        "calculable_cases": calculable,
        "question_exact_match_cases": len(questions),
        "question_exact_match_ids": questions,
        "non_gold_exact_match_cases": len(non_gold_evidence),
        "non_gold_exact_match_evidence": non_gold_evidence,
    }


def cite_all(cases):
    passed = []
    full_recall = precision = 0
    for case in cases:
        gold = case["gold"]
        answer = {
            "verdict": gold["verdict"],
            "repair": gold["repair"],
            "evidence_ids": [item["id"] for item in case["evidence"]],
        }
        if case.get("numeric_target") is not None:
            numeric = gold.get("numeric_result")
            answer["result"] = Decimal(numeric["value"]) if numeric is not None else None
        scored = score(case, answer)
        full_recall += scored["checks"]["evidence_coverage"]
        precision += scored["checks"]["evidence_precision"]
        if scored["strict_pass"]:
            passed.append(case["id"])
    return {
        "full_group_recall": full_recall,
        "evidence_precision": precision,
        "strict_pass": len(passed),
        "strict_pass_ids": passed,
    }


def last_question_openers(cases):
    counts = {label: Counter() for label in VERDICTS}
    for case in cases:
        sentences = re.split(r"(?<=[.!?])\s+", case["question"])
        questions = [sentence for sentence in sentences if sentence.rstrip().endswith("?")]
        tokens = words(questions[-1]) if questions else []
        counts[case["gold"]["verdict"]][tokens[0] if tokens else "(no explicit question)"] += 1
    return counts


def summarize(cases, predictions):
    return {
        "cases": len(cases),
        "families": len({case["family"] for case in cases}),
        "verdicts": dict(Counter(case["gold"]["verdict"] for case in cases)),
        "surface_cross_fit": prediction_summary(cases, predictions),
        "last_question_openers_by_verdict": last_question_openers(cases),
        "literal_number_matches": direct_matches(cases),
        "cite_all_with_gold_outcomes": cite_all(cases),
    }


def cohort(case):
    return "wdi_transfer" if case["family"].startswith("wdi_") else "authored"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs="+", default=sorted(VALIDATION.glob("*.jsonl")))
    args = parser.parse_args()
    splits = {path.stem: load_cases([path]) for path in args.data}
    if len(splits) != len(args.data):
        parser.error("File stems must be distinct so that each split has a unique label.")
    all_cases = [case for cases in splits.values() for case in cases]
    if len({case["id"] for case in all_cases}) != len(all_cases):
        parser.error("Case IDs must be unique across input splits.")

    result = {"cohorts": {}, "splits": {}}
    for name in ("authored", "wdi_transfer"):
        cases = [case for case in all_cases if cohort(case) == name]
        if not cases:
            continue
        predictions = cross_fitted_predictions(cases)
        result["cohorts"][name] = summarize(cases, predictions)
        for split, source_cases in splits.items():
            selected = [case for case in source_cases if cohort(case) == name]
            if selected:
                result["splits"].setdefault(split, {})[name] = summarize(selected, predictions)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
