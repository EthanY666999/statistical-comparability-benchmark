"""Reconstruct every formal prompt and recalculate the archived GPT scores offline."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import sys


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(study):
    frozen = study / "frozen-code"
    manifest = read_json(study / "freeze.json")
    for section in ("data_sha256", "scoring_and_runner_sha256"):
        for relative, expected in manifest[section].items():
            digest = sha256((frozen / relative).read_bytes()).hexdigest()
            require(digest == expected, f"Frozen fingerprint differs for {relative}.")
    sys.path.insert(0, str(frozen))
    from comparison_bench.dataset import load_cases, prompt_for_batch
    from comparison_bench.metrics import score, score_program, summarize

    cases = load_cases([frozen / relative for relative in manifest["data_sha256"]])
    random.Random(manifest["seed"]).shuffle(cases)
    case_ids = [case["id"] for case in cases]
    require(len(case_ids) == manifest["case_count"], "Frozen case count differs.")
    size = manifest["batch_size"]
    expected_batches = [cases[i:i + size] for i in range(0, len(cases), size)]
    result = {}
    for name, (backend, model, view, mode) in manifest["conditions"].items():
        if backend != "codex":
            continue
        run = study / name
        require((run / "summary.json").is_file(), f"{name} is still missing a summary.")
        config = read_json(run / "config.json")
        expected_config = {
            "backend": backend, "model": model, "view": view, "numeric_mode": mode,
            "case_ids": case_ids, "source_hashes": manifest["data_sha256"],
            "seed": manifest["seed"], "batch_size": size, "effort": manifest["reasoning_effort"],
            "expected_batches": len(expected_batches),
        }
        for key, value in expected_config.items():
            require(config.get(key) == value, f"{name} has a different {key}.")
        rows = []
        prompt_count = 0
        for index, batch in enumerate(expected_batches, start=1):
            path = run / f"call-{index:03d}.json"
            if not path.exists():
                continue
            packet = read_json(path)
            require(packet["cases"] == [case["id"] for case in batch], f"{path} case order differs.")
            require(packet["prompt"] == prompt_for_batch(batch, view, mode), f"{path} prompt differs.")
            require(packet["backend"] == backend, f"{path} backend differs.")
            require(len(packet["rows"]) == len(batch), f"{path} case count differs.")
            for case, row in zip(batch, packet["rows"]):
                require(
                    (row["id"], row["family"], row["call_id"]) == (
                        case["id"], case["family"], packet["call_id"]
                    ),
                    f"{path} row metadata differs.",
                )
                grade = score_program(case, row["answer"]) if mode == "program" else score(case, row["answer"], view)
                require(grade == row["score"], f"{path} score differs for {row['id']}.")
                rows.append(row)
            prompt_count += 1
        summary = read_json(run / "summary.json")
        reconstructed = summarize(rows, len(cases), view)
        for key, value in reconstructed.items():
            require(summary.get(key) == value, f"{name} summary differs for {key}.")
        result[name] = {
            "prompts_verified": prompt_count,
            "expected_prompts": len(expected_batches),
            "scores_recomputed": len(rows),
            "scored_cases": reconstructed["evaluated"],
            "transport_errors": reconstructed["execution_errors"],
            "parse_errors": reconstructed["parse_errors"],
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.study.resolve()), indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
