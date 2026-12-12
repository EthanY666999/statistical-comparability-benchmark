"""Rescore completed V1 GPT responses under separate post hoc grading variants."""

import argparse
from collections import Counter
from copy import deepcopy
from decimal import Decimal
import json
from pathlib import Path
import re
import sys


PLACES = {"one": 1, "two": 2, "three": 3}
EXPLICIT_DECIMALS = re.compile(r"\b(?:rounded to|to|at) (one|two|three) decimal(?:s| places?)?\b")
CONVERSION = "val-eu-shares-solar-units"
THRESHOLD = "val-eu-nhs-attendance-scenario"
UNCERTAIN = "val-eu-nhs-trial-cohort"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def variants(cases):
    normal, conversion, ambiguity = {}, {}, {}
    for case_id, case in cases.items():
        if not case_id.startswith("val-eu-") or case_id == THRESHOLD:
            continue
        target = case.get("numeric_target") or ""
        declaration = EXPLICIT_DECIMALS.search(target)
        numeric = case["gold"].get("numeric_result")
        if declaration is None or numeric is None or Decimal(numeric["abs_tol"]) != 0:
            continue
        modified = deepcopy(case)
        places = PLACES[declaration[1]]
        modified["gold"]["numeric_result"]["abs_tol"] = str(Decimal("0.5").scaleb(-places))
        (conversion if case_id == CONVERSION else normal)[case_id] = modified
    alternative = deepcopy(cases[UNCERTAIN])
    alternative["gold"]["verdict"] = "invalid"
    alternative["gold"]["repair_alternatives"] = ["harmonize_definition"]
    ambiguity[UNCERTAIN] = alternative
    return {
        "ordinary_rounded_decimal_half_step": normal,
        "unit_conversion_half_step": conversion,
        "documented_incompatibility_alternate_label": ambiguity,
    }


def audit(study):
    frozen = study / "frozen-code"
    manifest = read_json(study / "freeze.json")
    sys.path.insert(0, str(frozen))
    from comparison_bench.dataset import load_cases
    from comparison_bench.metrics import score, score_program
    from comparison_bench.study import _config_and_rows

    cases = {case["id"]: case for case in load_cases([frozen / rel for rel in manifest["data_sha256"]])}
    modifications = variants(cases)
    result = {
        "variants": {key: sorted(changes) for key, changes in modifications.items()},
        "threshold_intentionally_exact": THRESHOLD,
        "scores": {},
        "meaning": "Post hoc sensitivities from cached answers, with exact count and threshold labels fixed.",
    }
    for condition, (backend, _, view, mode) in manifest["conditions"].items():
        if view != "full" or backend != "codex":
            continue
        run = study / condition
        if not (run / "summary.json").is_file():
            raise ValueError(f"{run.name} is incomplete.")
        config, rows = _config_and_rows(run)
        if config["source_hashes"] != manifest["data_sha256"]:
            raise ValueError(f"{run.name} source digests differ from the freeze.")
        scorer = score_program if mode == "program" else score
        evaluated = [row for row in rows.values() if "execution_error" not in row and not row["id"].startswith("wdi-")]
        base_strict = sum(row["score"]["strict_pass"] for row in evaluated)
        effects = {}
        for name, changed in modifications.items():
            gains = Counter()
            moves = {}
            for case_id, case in changed.items():
                row = rows.get(case_id)
                if not row or "execution_error" in row:
                    continue
                original = row["score"]
                rescored = scorer(case, row["answer"])
                if name == "documented_incompatibility_alternate_label":
                    strict = original["strict_pass"] or rescored["strict_pass"]
                    verdict = original["checks"]["verdict"] or rescored["checks"]["verdict"]
                    joint = original["verdict_and_repair"] or rescored["verdict_and_repair"]
                    rescored = {**rescored, "strict_pass": strict, "verdict_and_repair": joint}
                    rescored["checks"]["verdict"] = verdict
                changes = {
                    "strict": int(rescored["strict_pass"]) - int(original["strict_pass"]),
                    "verdict": int(rescored["checks"]["verdict"]) - int(original["checks"]["verdict"]),
                    "verdict_and_repair": int(rescored["verdict_and_repair"]) - int(original["verdict_and_repair"]),
                    "numeric": int(rescored["checks"].get("numeric_result", False))
                    - int(original["checks"].get("numeric_result", False)),
                }
                gains.update(changes)
                if any(changes.values()):
                    moves[case_id] = changes
            effects[name] = {
                "changes": dict(gains),
                "authored_strict_after": base_strict + gains["strict"],
                "case_changes": moves,
            }
        result["scores"][condition] = {
            "authored_evaluated": len(evaluated), "authored_strict_frozen": base_strict,
            "variants": effects,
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
