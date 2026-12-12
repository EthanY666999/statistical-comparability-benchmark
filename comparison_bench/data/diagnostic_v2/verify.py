"""Validate the V2 diagnostic packets, without model calls."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path.insert(0, str(PROJECT))

from comparison_bench.__main__ import _reference
from comparison_bench.dataset import (
    evidence_aliases,
    load_cases,
    measurement_aliases,
    prompt_for_batch,
)
from comparison_bench.metrics import score
from scripts.verify_numeric_witnesses import verify as verify_witnesses


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def by_id(items):
    return {item["id"]: item for item in items}


def changed_ids(left, right):
    left_by_id, right_by_id = by_id(left), by_id(right)
    assert list(left_by_id) == list(right_by_id), "Item identifiers or input order changed."
    return {key for key in left_by_id if left_by_id[key] != right_by_id[key]}


def check_score(cases):
    for case in cases:
        answer = _reference(case, "full")
        assert score(case, answer)["strict_pass"], case["id"]
        cite_all = {**answer, "evidence_ids": list(by_id(case["evidence"]))}
        assert not score(case, cite_all)["checks"]["evidence_precision"], case["id"]


def main():
    metadata = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    for parent in (metadata["parent_data"], metadata["parent_witnesses"]):
        assert digest(PROJECT / parent["path"]) == parent["sha256"], parent["path"]
    for name, expected in metadata["data_sha256"].items():
        assert digest(HERE / name) == expected, name

    source = by_id(load_cases([PROJECT / metadata["parent_data"]["path"]]))
    original_path, neutral_path = (HERE / f"wording_{arm}.jsonl" for arm in ("original", "neutral"))
    original, neutral = load_cases([original_path]), load_cases([neutral_path])
    assert list(by_id(original)) == list(by_id(neutral)) == metadata["wording_case_ids"]
    by_family = defaultdict(Counter)
    for old, new in zip(original, neutral):
        assert old == source[old["id"]], old["id"]
        assert old["question"] != new["question"], old["id"]
        assert new == {**old, "question": new["question"]}, old["id"]
        by_family[new["family"]][new["gold"]["verdict"]] += 1
    assert len(by_family) == 4
    assert all(counts == {"valid": 1, "invalid": 1, "insufficient": 1} for counts in by_family.values())

    pair_path, substitution_path = (HERE / f"pairs_{arm}.jsonl" for arm in ("original", "substitution"))
    originals, substitutions = load_cases([pair_path]), load_cases([substitution_path])
    assert len(originals) == len(substitutions) == len(metadata["paired_cases"])
    for old, new, info in zip(originals, substitutions, metadata["paired_cases"]):
        assert old["id"] == new["id"] == info["id"]
        frozen = source[info["v1_source"]]
        assert old == {**frozen, "id": old["id"], "question": old["question"]}
        assert old["question"] == new["question"]
        assert old["numeric_target"] == new["numeric_target"]
        assert old["family"] == new["family"] == info["source_family"]
        assert list(evidence_aliases(old)) == list(evidence_aliases(new))
        assert list(measurement_aliases(old)) == list(measurement_aliases(new))
        assert changed_ids(old["evidence"], new["evidence"]) == {info["changed_evidence_id"]}
        assert changed_ids(old["measurements"], new["measurements"]) == set(info["changed_measurement_ids"])
        assert prompt_for_batch([old], "question-only", opaque_case_ids=True) == prompt_for_batch(
            [new], "question-only", opaque_case_ids=True
        )
        assert old["gold"]["verdict"] == info["baseline_verdict"]
        assert new["gold"]["verdict"] == info["substitution_verdict"]
        assert old["gold"]["verdict"] != new["gold"]["verdict"]
        assert new["gold"]["numeric_result"] is None

    for arm in (original, neutral, originals, substitutions):
        check_score(arm)
    neutral_witnesses = verify_witnesses([neutral_path], [HERE / "wording_witnesses.jsonl"], True)
    pair_witnesses = verify_witnesses([pair_path], [HERE / "pair_witnesses.jsonl"], True)
    print(json.dumps({
        "version": metadata["version"],
        "wording_cases": len(neutral),
        "wording_family_count": len(by_family),
        "matched_pairs": len(originals),
        "matched_substitution_verdicts": dict(Counter(c["gold"]["verdict"] for c in substitutions)),
        "matched_question_only_prompts_identical": len(substitutions),
        "strict_references_and_cite_all_rejections": sum(map(len, (original, neutral, originals, substitutions))),
        "verified_numeric_witnesses": neutral_witnesses["verified"] + pair_witnesses["verified"],
    }, indent=2))


if __name__ == "__main__":
    main()
