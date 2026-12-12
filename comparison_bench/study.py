"""Compare frozen model runs with source-product resampling and exact pairing."""

import argparse
from collections import defaultdict
import json
from math import comb
from pathlib import Path
import random


def _config_and_rows(directory):
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    rows = {}
    for path in sorted(directory.glob("call-*.json")):
        packet = json.loads(path.read_text(encoding="utf-8"))
        for row in packet["rows"]:
            case_id = row["id"]
            if case_id in rows:
                raise ValueError(f"Repeated case {case_id!r} in {directory}.")
            rows[case_id] = row
    return config, rows


def _value(row, metric):
    result = row["score"]
    if metric == "strict":
        return result.get("strict_pass")
    if metric == "verdict":
        return result["checks"]["verdict"]
    if metric == "repair":
        return result.get("verdict_and_repair")
    if metric == "calculable":
        return result["checks"]["numeric_result"] if result.get("has_calculable_target") else None
    raise ValueError(f"Unknown metric {metric!r}.")


def _source_cluster(family):
    return "world_bank_wdi" if family.startswith("wdi_") else family


def _interval(groups, reps, seed):
    clusters = list(groups.values())
    if len(clusters) < 2:
        return None
    randomizer = random.Random(seed)
    rates = []
    for _ in range(reps):
        sample = randomizer.choices(clusters, k=len(clusters))
        observations = sum(len(values) for values in sample)
        rates.append(sum(sum(values) for values in sample) / observations)
    rates.sort()
    return [rates[int(0.025 * (reps - 1))], rates[int(0.975 * (reps - 1))]]


def paired_results(left, right, metric="strict", subset="all", reps=5000, seed=113):
    a_config, a_rows = _config_and_rows(left)
    b_config, b_rows = _config_and_rows(right)
    for key in ("case_ids", "batch_size", "prompt_protocol", "source_hashes", "effort"):
        if a_config.get(key) != b_config.get(key):
            raise ValueError(f"Runs differ in the frozen {key}.")
    if subset not in ("all", "authored", "wdi"):
        raise ValueError("Unknown comparison cohort.")

    paired = defaultdict(int)
    offsets = defaultdict(list)
    left_yes = right_yes = attempted_pairs = missing = unavailable = 0
    for case_id in a_config["case_ids"]:
        wdi = case_id.startswith("wdi-")
        if (subset == "authored" and wdi) or (subset == "wdi" and not wdi):
            continue
        a,b=a_rows.get(case_id),b_rows.get(case_id)
        if a is None or b is None:
            missing += 1
            continue
        attempted_pairs += 1
        if "execution_error" in a or "execution_error" in b:
            unavailable += 1
            continue
        if a["family"] != b["family"] or a["score"]["gold_verdict"] != b["score"]["gold_verdict"]:
            raise ValueError(f"Family or verdict label differs for {case_id!r}.")
        x,y=_value(a,metric),_value(b,metric)
        if x is None and y is None:
            continue
        if x is None or y is None:
            raise ValueError(f"Metric eligibility differs for {case_id!r}.")
        left_yes += int(x)
        right_yes += int(y)
        name=("neither","right_only","left_only","both")[2*int(x)+int(y)]
        paired[name] += 1
        offsets[_source_cluster(a["family"])].append(int(y)-int(x))

    n=sum(paired.values())
    discordant=paired["left_only"]+paired["right_only"]
    exact_p=(
        min(1.0,2*sum(comb(discordant,j) for j in range(min(paired["left_only"],paired["right_only"])+1))/2**discordant)
        if discordant else 1.0
    )
    return {
        "metric":metric, "cohort":subset, "paired_scored":n, "source_clusters":len(offsets),
        "unattempted_pairs":missing, "attempted_pairs":attempted_pairs,
        "pairs_with_execution_errors":unavailable,
        "left_model":a_config.get("model"), "right_model":b_config.get("model"),
        "left_mode":a_config.get("numeric_mode","direct"), "right_mode":b_config.get("numeric_mode","direct"),
        "left_correct":left_yes, "right_correct":right_yes,
        "paired_counts":{key:paired[key] for key in ("both","left_only","right_only","neither")},
        "right_minus_left":(right_yes-left_yes)/n if n else None,
        "source_cluster_bootstrap_95_interval":_interval(offsets,reps,seed),
        "paired_exact_mcnemar_p_unadjusted_descriptive":exact_p if n else None,
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left",type=Path)
    parser.add_argument("right",type=Path)
    parser.add_argument("--metric",choices=("strict","verdict","repair","calculable"),default="strict")
    parser.add_argument("--subset",choices=("all","authored","wdi"),default="all")
    args=parser.parse_args()
    print(json.dumps(paired_results(args.left,args.right,args.metric,args.subset),indent=2))


if __name__ == "__main__":
    main()
