"""Estimate paired precision and power under documented benchmark expansion scenarios."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from math import exp, lgamma, log, log1p, sqrt
from pathlib import Path
from statistics import NormalDist, mean, pvariance, variance
import json
import sys


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from comparison_bench.study import _config_and_rows, _interval


NORMAL = NormalDist()


def paired_groups(directory):
    cfg, a = _config_and_rows(directory / "opaque-sol-61")
    b = {}
    for name in ("opaque-sol", "opaque-rest-sol"):
        _, rows = _config_and_rows(directory / name)
        if b.keys() & rows.keys():
            raise ValueError("Sol 6.2 run partitions overlap.")
        b.update(rows)
    groups, labels, cohorts = defaultdict(list), Counter(), defaultdict(Counter)
    if set(a) != set(b) or set(a) != set(cfg["case_ids"]):
        raise ValueError("Strong-model run coverage differs.")
    for case_id in cfg["case_ids"]:
        if case_id.startswith("wdi-"):
            continue
        x, y = a[case_id], b[case_id]
        if any("execution_error" in row for row in (x, y)):
            continue
        if x["family"] != y["family"] or x["score"]["gold_verdict"] != y["score"]["gold_verdict"]:
            raise ValueError(f"Pair metadata differs for {case_id}.")
        label = x["score"]["gold_verdict"]
        ax, by = (r["score"]["strict_pass"] for r in (x, y))
        delta = int(ax) - int(by)
        labels[label] += 1
        groups[x["family"]].append(delta)
        counts = cohorts[label]
        counts[("neither", "sol62_only", "sol61_only", "both")[2 * ax + by]] += 1
        counts["sol61_verdict_correct"] += x["score"]["checks"]["verdict"]
        counts["sol62_verdict_correct"] += y["score"]["checks"]["verdict"]
    return groups, labels, cohorts


def pilot(groups, labels, cohorts):
    units = list(groups.values())
    values = [val for group in units for val in group]
    n, k = len(values), len(units)
    counts = Counter(values)
    delta = mean(values)
    sizes = [len(group) for group in units]
    iid = sqrt(variance(values) / n)
    cluster = sqrt(k / (k - 1) * sum(sum(x - delta for x in group) ** 2 for group in units)) / n
    between = sum(len(group) * (mean(group) - delta) ** 2 for group in units) / (k - 1)
    within = sum(sum((val - mean(group)) ** 2 for val in group) for group in units) / (n - k)
    effective_cluster_size = (n - sum(m * m for m in sizes) / n) / (k - 1)
    raw_icc = (between - within) / (between + (effective_cluster_size - 1) * within)
    return {
        "paired": n, "product_clusters": k, "product_sizes": sorted(sizes),
        "mean_product_size": mean(sizes), "product_size_cv": sqrt(pvariance(sizes)) / mean(sizes),
        "discordant": counts[-1] + counts[1], "sol61_only": counts[1], "sol62_only": counts[-1],
        "discordance_rate": (counts[-1] + counts[1]) / n, "sol61_minus_sol62": delta,
        "per_label_n": dict(labels), "per_label_pair_counts": cohorts,
        "product_bootstrap_95": _interval(groups, 5000, 113),
        "iid_se": iid, "product_cluster_sandwich_se": cluster, "variance_inflation": (cluster / iid) ** 2,
        "raw_difference_icc_method_of_moments": raw_icc,
        "within_product_signed_difference": {
            key: {"cases": len(vals), "sol61_only": vals.count(1), "sol62_only": vals.count(-1)}
            for key, vals in sorted(groups.items())
        },
    }


def critical(alpha, clusters=None):
    z = NORMAL.inv_cdf(1 - alpha / 2)
    if clusters is None:
        return z
    df = clusters - 1
    return z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)


def normal_power(n, q, delta, alpha, inflation=1.0, clusters=None):
    se_null = sqrt(q * inflation / n)
    se_alt = sqrt((q - delta**2) * inflation / n)
    cut = critical(alpha, clusters) * se_null
    return NORMAL.cdf((delta - cut) / se_alt) + NORMAL.cdf((-cut - delta) / se_alt)


def binomial(n, k, prob):
    return exp(lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1) + k * log(prob) + (n - k) * log1p(-prob))


@lru_cache(maxsize=None)
def rejection_cutoff(discordant, alpha):
    cumulative = 0.0
    cutoff = -1
    for fewer in range(discordant // 2 + 1):
        cumulative += binomial(discordant, fewer, 0.5)
        if 2 * cumulative > alpha:
            break
        cutoff = fewer
    return cutoff


def independent_exact_power(n, q, delta, alpha):
    sign_prob = (q + delta) / (2 * q)
    power = 0.0
    for discordant in range(1, n + 1):
        prevalence = binomial(n, discordant, q)
        if prevalence < 1e-14:
            continue
        cutoff = rejection_cutoff(discordant, alpha)
        if cutoff < 0:
            continue
        power += prevalence * (
            sum(binomial(discordant, i, sign_prob) for i in range(cutoff + 1))
            + sum(binomial(discordant, i, sign_prob) for i in range(discordant - cutoff, discordant + 1))
        )
    return power


def wilson_half_width(n, p=0.75):
    z = critical(0.05)
    return z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)


def design(report, delta=0.05):
    observed_q = report["discordance_rate"]
    fixed = (("observed_q", observed_q), ("lower_q", 0.08), ("higher_q", 0.18), ("challenge_q", 0.25))
    scenarios = []
    for n, clusters in ((300, 40), (400, 40), (400, 50), (500, 55)):
        for name, q in fixed:
            de = report["variance_inflation"]
            planning_de = 1 + (n / clusters - 1) * 0.04
            estimated_icc_de = 1 + (n / clusters - 1) * max(0, report["raw_difference_icc_method_of_moments"])
            scenarios.append({
                "n": n, "product_clusters": clusters, "discordance": q, "q_scenario": name,
                "published_v1_sqrt_scaling_half_width": 0.079 * sqrt(90 / n),
                "independent_exact_power": independent_exact_power(n, q, delta, 0.05),
                "fixed_pilot_inflation": de,
                "power_at_pilot_inflation": normal_power(n, q, delta, 0.05, de, clusters),
                "power_at_illustrative_icc_0.04": normal_power(n, q, delta, 0.05, planning_de, clusters),
                "power_at_observed_icc": normal_power(n, q, delta, 0.05, estimated_icc_de, clusters),
                "half_width_at_illustrative_icc_0.04": critical(0.05, clusters) * sqrt((q - delta**2) * planning_de / n),
                "power_at_three_comparison_bonferroni_alpha": normal_power(n, q, delta, 0.05 / 3, de, clusters),
            })
    required = []
    for name, q in fixed:
        for inflation in (1.0, report["variance_inflation"], 1.4):
            for alpha in (0.05, 0.05 / 3):
                n = next(v for v in range(30, 5001) if normal_power(v, q, delta, alpha, inflation, max(30, v // 8)) >= 0.8)
                required.append({"q_scenario": name, "discordance": q, "inflation": inflation, "alpha": alpha, "approx_n_for_80pct_power": n})
    minority = {
        str(n): {
            "independent_half_width_at_75pct": wilson_half_width(n),
            "effective_sample_half_width_at_inflation_1.2": wilson_half_width(n / 1.2),
            "independent_half_width_at_50pct": wilson_half_width(n, 0.5),
        }
        for n in (21, 60, 72, 75, 80, 90, 100, 110, 115)
    }
    return {"target_paired_difference": delta, "scenarios": scenarios, "required_for_80pct": required,
            "insufficient_label_wilson_sensitivity": minority}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("formal", type=Path)
    args = parser.parse_args()
    estimates = pilot(*paired_groups(args.formal))
    print(json.dumps({"pilot": estimates, "design": design(estimates)}, indent=2))
