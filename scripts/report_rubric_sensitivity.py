"""Regrade saved V1 replies under documented, post hoc rubric alternatives."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys


PROJECT = Path(__file__).resolve().parents[1]
PROFILES = {
    "repair_only": {"repair"},
    "citation_only": {"evidence"},
    "joint_rubric": {"repair", "evidence"},
    "optional_aspiration": {"optional_aspiration"},
    "program_operand_role": {"operand_role"},
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def overlay(cases, rules, available_profiles, validate):
    adjusted = {}
    blocked = {}
    for rule in rules:
        if rule["profile"] not in available_profiles:
            continue
        case_id = rule["id"]
        if case_id not in cases:
            raise ValueError(f"Unrecognized rubric sensitivity case {case_id}.")
        if case_id not in adjusted:
            adjusted[case_id] = deepcopy(cases[case_id])
        gold = adjusted[case_id]["gold"]
        if rule.get("repair_add"):
            gold["repair_alternatives"] = sorted(set(gold.get("repair_alternatives", [])) | set(rule["repair_add"]))
        if rule.get("groups"):
            gold["required_evidence_groups"] = rule["groups"]
        if rule.get("optional_add"):
            gold["optional_evidence_ids"] = sorted(set(gold.get("optional_evidence_ids", [])) | set(rule["optional_add"]))
        if rule.get("disallowed_input_evidence"):
            blocked[case_id] = set(rule["disallowed_input_evidence"])
        validate(adjusted[case_id])
    return adjusted, blocked


def compare(a, b, cases, interval):
    ids = sorted(a.keys() & b.keys())
    groups = defaultdict(list)
    counts = Counter({"both": 0, "left_only": 0, "right_only": 0, "neither": 0})
    n = 0
    for cid in ids:
        if cid.startswith("wdi-"):
            continue
        left, right = a[cid], b[cid]
        counts[("neither", "right_only", "left_only", "both")[2 * int(left) + int(right)]] += 1
        groups[cases[cid]["family"]].append(int(right) - int(left))
        n += 1
    return {
        "paired_authored": n, "pair_counts": counts,
        "right_minus_left": (counts["right_only"] - counts["left_only"]) / n if n else None,
        "cluster_95_interval": interval(groups, 5000, 113),
    }


def report(study, policy):
    frozen = study / "frozen-code"
    freeze = read_json(study / "freeze.json")
    for path, expected in freeze["data_sha256"].items():
        if sha256((frozen / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen data changed at {path}.")
    sys.path.insert(0, str(frozen))
    from comparison_bench.__main__ import _reference
    from comparison_bench.dataset import _validate, load_cases
    from comparison_bench.metrics import score, score_program
    from comparison_bench.study import _config_and_rows, _interval

    cases = {c["id"]: c for c in load_cases([frozen / path for path in freeze["data_sha256"]])}
    conditions = {}
    for name, (backend, _, view, mode) in freeze["conditions"].items():
        if backend == "codex" and view == "full":
            directory = study / name
            if not (directory / "summary.json").is_file():
                raise ValueError(f"Frozen run is incomplete: {name}.")
            config, rows = _config_and_rows(directory)
            if config["source_hashes"] != freeze["data_sha256"]:
                raise ValueError(f"Source fingerprints differ in {name}.")
            conditions[name] = (mode, {
                cid: row for cid, row in rows.items() if "execution_error" not in row
            })
    profiles = {}
    for profile, keys in PROFILES.items():
        adjusted, blocked = overlay(cases, policy["rules"], keys, _validate)
        scores, diagnostics = {}, {}
        for condition, (mode, rows) in conditions.items():
            grader = score_program if mode == "program" else score
            scored, edited = {}, {}
            for cid, row in rows.items():
                baseline = row["score"]
                grade = grader(adjusted[cid], row["answer"]) if cid in adjusted else baseline
                strict = grade["strict_pass"]
                anchors = grade.get("formula_trace", {}).get("input_evidence_ids", [])
                if set(anchors).intersection(blocked.get(cid, [])):
                    strict = False
                scored[cid] = strict
                if strict != baseline["strict_pass"]:
                    edited[cid] = int(strict) - int(baseline["strict_pass"])
            scores[condition] = scored
            diagnostics[condition] = {
                "authored_strict": sum(ok for cid, ok in scored.items() if not cid.startswith("wdi-")),
                "wdi_strict": sum(ok for cid, ok in scored.items() if cid.startswith("wdi-")),
                "changed_cases": edited,
            }
        cite_all_passes = 0
        for cid, case in cases.items():
            case = adjusted.get(cid, case)
            reference = _reference(case, "full")
            reference["evidence_ids"] = [p["id"] for p in case["evidence"]]
            cite_all_passes += score(case, reference)["strict_pass"]
        profiles[profile] = {
            "edited_rubrics": len(adjusted), "cite_all_with_gold_strict": cite_all_passes,
            "conditions": diagnostics,
            "sol_minus_luna_direct": compare(scores["luna-direct"], scores["sol-direct"], cases, _interval),
        }
    return {"reviewed_cases": policy["reviewed_cases"], "post_hoc_profiles": profiles}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--policy", type=Path, default=PROJECT / "paper/V1_RUBRIC_SENSITIVITY.json")
    args = parser.parse_args()
    try:
        print(json.dumps(report(args.study.resolve(), read_json(args.policy)), indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
