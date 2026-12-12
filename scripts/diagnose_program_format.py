"""Separate program-mode envelope failures from within-envelope arithmetic."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys


def isolated_object(response, case_id, parse):
    """Recover a complete value without correcting its text or inserting fields."""
    pattern = re.compile(re.escape(json.dumps(case_id)) + r"\s*:\s*")
    matches = list(pattern.finditer(response))
    if len(matches) != 1:
        return None
    start = matches[0].end()
    try:
        obj, end = json.JSONDecoder().raw_decode(response, start)
        if not isinstance(obj, dict):
            return None
        trailing = response[end:].lstrip()
        if trailing and not trailing.startswith((",", "}")):
            return None
        return parse(response[start:end])
    except ValueError:
        return None


def audit(study):
    frozen = study / "frozen-code"
    sys.path.insert(0, str(frozen))
    from comparison_bench.__main__ import _map_evidence
    from comparison_bench.dataset import load_cases
    from comparison_bench.metrics import score_program
    from comparison_bench.study import _config_and_rows
    from comparison_bench.transport import parse_answer

    result = {}
    for model in ("luna", "sol"):
        direct, program = study / f"{model}-direct", study / f"{model}-program"
        for path in (direct, program):
            if not (path / "summary.json").exists():
                raise ValueError(f"{path.name} is missing a completed summary.")
        configuration, programmed = _config_and_rows(program)
        direct_config, numeric = _config_and_rows(direct)
        for key in ("case_ids", "model", "effort", "source_hashes"):
            if configuration[key] != direct_config[key]:
                raise ValueError(f"{model} has non-matching {key}.")
        cases = {
            case["id"]: case for case in load_cases([frozen / path for path in configuration["source_hashes"]])
        }
        envelopes = {}
        extracted = {}
        for call_file in sorted(program.glob("call-*.json")):
            packet = json.loads(call_file.read_text(encoding="utf-8"))
            if "parse_error" not in packet:
                continue
            envelopes[call_file.name] = {
                "error": packet["parse_error"], "cases": len(packet["cases"]),
                "authored": sum(not case_id.startswith("wdi-") for case_id in packet["cases"]),
            }
            for case_id in packet["cases"]:
                value = isolated_object(packet["response"], case_id, parse_answer)
                if value is not None:
                    answer = _map_evidence(value, packet["evidence_aliases"][case_id])
                    extracted[case_id] = score_program(cases[case_id], answer)

        cohort = {}
        for label in ("authored", "wdi"):
            ids = [cid for cid in configuration["case_ids"] if cid.startswith("wdi-") == (label == "wdi")]
            counts = Counter()
            for case_id in ids:
                a, b = numeric.get(case_id), programmed.get(case_id)
                if a is None or b is None:
                    counts["missing_pair"] += 1
                    continue
                if "execution_error" in a or "execution_error" in b:
                    counts["transport_pair"] += 1
                    continue
                counts["nontransport_pairs"] += 1
                calculable = b["score"]["has_calculable_target"]
                if "parse_error" in b:
                    counts["program_parse_case"] += 1
                    counts["program_parse_calculable"] += calculable
                    if case_id in extracted:
                        counts["values_recovered"] += 1
                        if calculable:
                            counts["calculable_values_recovered"] += 1
                            counts["recovered_calculable_correct"] += extracted[case_id]["checks"]["numeric_result"]
                        counts["extracted_strict_pass"] += extracted[case_id]["strict_pass"]
                if calculable and "parse_error" not in a and "parse_error" not in b:
                    counts["parse_clean_calculable_pairs"] += 1
                    counts["direct_numeric_correct"] += a["score"]["checks"]["numeric_result"]
                    counts["program_numeric_correct"] += b["score"]["checks"]["numeric_result"]
            cohort[label] = dict(counts)
        result[model] = {
            "malformed_envelopes": envelopes, "by_cohort": cohort,
            "interpretation": "The parse-clean subset and extraction are retrospective. "
                              "The formal primary counts retain malformed responses as failures.",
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
