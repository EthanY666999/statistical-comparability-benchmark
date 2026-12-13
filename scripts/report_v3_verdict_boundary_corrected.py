"""Replay the sealed verdict-wording study with corrected pair outcome labels."""

import argparse
from pathlib import Path

import run_v3_verdict_boundary as sealed


def report(exchange, directory):
    freeze, prompts, cohort, originals = sealed.design(exchange)
    freeze_hash = sealed.verify_freeze(directory, freeze, prompts)
    result = sealed.replay(directory, freeze, freeze_hash, prompts, cohort, originals)
    result["analysis_version"] = "corrected-pair-label-order-v2"
    result["correction"] = (
        "The first analysis interchanged the original-only and revised-only contingency cells. "
        "Their counts and the within-model change are corrected here. The independent four-way "
        "matched gaps and underlying scores are unchanged."
    )
    for model in result["model_results"].values():
        for pair in model["pairs"].values():
            counts = pair["contingency"]
            counts["original_only"], counts["revised_only"] = counts["revised_only"], counts["original_only"]
            n = pair["paired_cases"]
            pair["revised_minus_original"] = (counts["revised_only"] - counts["original_only"]) / n if n else None

    common = result["four_way_joint_returned_cases"]
    models = result["model_results"]
    for metric, cross_model in result["four_way_matched_gaps"].items():
        sol61, sol62 = (models[alias]["pairs"][metric] for alias in ("sol61", "sol62"))
        if not common or any(pair["paired_cases"] != common for pair in (sol61, sol62)):
            continue
        for arm in ("original", "revised"):
            correct = [p["contingency"]["both_pass"] + p["contingency"][f"{arm}_only"] for p in (sol61, sol62)]
            sealed.require((correct[1] - correct[0]) / common == cross_model[f"{arm}_sol62_minus_sol61"],
                           f"The corrected {arm} counts do not match the independent {metric} comparison.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exchange", type=Path, default=sealed.EXCHANGE)
    parser.add_argument("--directory", type=Path, default=sealed.OUTPUT)
    args = parser.parse_args()
    try:
        result = report(args.exchange.resolve(), args.directory.resolve())
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")
    print(sealed.encode(result).decode("utf-8"), end="")


if __name__ == "__main__":
    main()
