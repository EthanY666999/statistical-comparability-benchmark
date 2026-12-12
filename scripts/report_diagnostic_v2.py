"""Report the paired V2 wording and evidence diagnostics from local model runs."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from comparison_bench.dataset import load_cases
from comparison_bench.study import _config_and_rows


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def paired(ids, left, right, metric):
    counts = Counter({"both_correct": 0, "left_only": 0, "right_only": 0, "neither": 0})
    for cid in ids:
        a, b = metric(left[cid]), metric(right[cid])
        counts[("neither", "right_only", "left_only", "both_correct")[2 * int(a) + int(b)]] += 1
    return dict(counts)


def summary(rows, planned):
    done = [x for x in rows.values() if "execution_error" not in x]
    checks = {}
    for row in done:
        for name, value in row["score"]["checks"].items():
            counts = checks.setdefault(name, Counter())
            counts["eligible"] += 1
            counts["correct"] += value
    return {
        "planned": planned, "attempted": len(rows), "evaluated": len(done),
        "unattempted": planned - len(rows), "transport_errors": len(rows) - len(done),
        "parse_errors": sum("parse_error" in row for row in done),
        "tool_policy_violations": sum("model_violation" in row for row in done),
        "strict_pass": sum(row["score"]["strict_pass"] for row in done) if done and "strict_pass" in done[0]["score"] else None,
        "checks": checks,
    }


def report(directory, require_complete):
    plan = read_json(directory / "run-plan.json")
    data = PROJECT / "comparison_bench/data/diagnostic_v2"
    for file, digest in plan["data_sha256"].items():
        if sha256((data / file).read_bytes()).hexdigest() != digest:
            raise ValueError(f"V2 fingerprint differs for {file}.")
    result = {}
    for label, model in plan["models"].items():
        runs = {}
        coverage = {}
        pending = []
        for condition, (file, view, size) in plan["conditions"].items():
            run = directory / f"{label}-{condition}"
            if not (run / "summary.json").is_file():
                pending.append(condition)
                continue
            config, rows = _config_and_rows(run)
            expected = {
                "model": model, "seed": plan["seed"], "effort": plan["effort"],
                "batch_size": size, "view": view, "numeric_mode": "direct",
                "prompt_protocol": "measurements-v4-opaque-ids",
            }
            if any(config[key] != value for key, value in expected.items()):
                raise ValueError(f"Settings differ from the plan in {run.name}.")
            if list(config["source_hashes"].values()) != [plan["data_sha256"][f"{file}.jsonl"]]:
                raise ValueError(f"Diagnostic input differs in {run.name}.")
            coverage[condition] = summary(rows, len(config["case_ids"]))
            runs[condition] = {cid: row for cid, row in rows.items() if "execution_error" not in row}
        if require_complete and pending:
            raise ValueError(f"{label} has pending V2 conditions: {', '.join(pending)}.")
        comparisons = {}
        verdict = lambda row: row["score"]["checks"]["verdict"]
        for view in ("question", "full"):
            a, b = f"wording-original-{view}", f"wording-neutral-{view}"
            if a not in runs or b not in runs:
                continue
            common = sorted(runs[a].keys() & runs[b].keys())
            pair = {"common_evaluated": len(common), "verdict": paired(common, runs[a], runs[b], verdict)}
            if view == "full":
                pair["strict"] = paired(common, runs[a], runs[b], lambda row: row["score"]["strict_pass"])
            comparisons[f"wording_{view}"] = pair
        full_a, full_b, question = "evidence-original-full", "evidence-substitution-full", "evidence-shared-question"
        if full_a in runs and full_b in runs and question in runs:
            common = sorted(runs[full_a].keys() & runs[full_b].keys() & runs[question].keys())
            source_cases = {case["id"]: case for case in load_cases([data / "pairs_substitution.jsonl"])}
            pairs = []
            for cid in common:
                original, changed, q = (runs[key][cid]["score"] for key in (full_a, full_b, question))
                pairs.append({
                    "case": cid, "source": source_cases[cid]["family"],
                    "original_gold": original["gold_verdict"], "substitution_gold": changed["gold_verdict"],
                    "original_prediction": original["predicted_verdict"],
                    "substitution_prediction": changed["predicted_verdict"],
                    "question_only_prediction_for_both": q["predicted_verdict"],
                    "both_full_verdicts_correct": original["checks"]["verdict"] and changed["checks"]["verdict"],
                    "both_full_strict": original["strict_pass"] and changed["strict_pass"],
                })
            comparisons["evidence_pairs"] = {
                "common_evaluated": len(common),
                "full_both_verdicts_correct": sum(row["both_full_verdicts_correct"] for row in pairs),
                "full_both_strict": sum(row["both_full_strict"] for row in pairs),
                "question_correct_original": sum(row["question_only_prediction_for_both"] == row["original_gold"] for row in pairs),
                "question_correct_substitution": sum(row["question_only_prediction_for_both"] == row["substitution_gold"] for row in pairs),
                "pairs": pairs,
            }
        result[label] = {"model": model, "coverage": coverage, "pending": pending, "contrasts": comparisons}
    return {"scope": plan["version"], "results": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    try:
        print(json.dumps(report(args.directory.resolve(), args.require_complete), indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
