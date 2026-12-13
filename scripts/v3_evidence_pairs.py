"""Freeze and score authentic evidence interventions with invariant questions."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
import random
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comparison_bench.dataset import _validate, load_cases, prompt_for_batch
from comparison_bench.metrics import score
from comparison_bench.study import _config_and_rows, _interval
from freeze_v3_scale import interleave
from report_neutral_v3 import MODELS, read_idle_run, verify_records
from run_v3_challenge import execute_conditions


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def verify_pair(pair, originals, mixed=False, metadata_only=False):
    decisive, alternate = (pair[field] for field in ("with_decisive_evidence", "without_decisive_evidence"))
    for case in (decisive, alternate):
        _validate(case)
    fixed = {"id", "family", "question", "numeric_target"}
    if any(decisive.get(key) != alternate.get(key) for key in fixed):
        raise ValueError(f"{pair['pair_id']}: case identity, question or numeric target changed.")
    kind = pair.get("contrast", "valid-to-insufficient")
    base = originals.get(decisive["id"])
    labels = [case["gold"]["verdict"] for case in (decisive, alternate)]
    if metadata_only:
        acceptable = {"valid-to-insufficient": ["valid", "insufficient"],
                      "invalid-to-insufficient": ["invalid", "insufficient"]}
        if kind == "label-preserving":
            if decisive["gold"] != alternate["gold"]:
                raise ValueError(f"{pair['pair_id']}: a sham must use the same gold.")
        elif acceptable.get(kind) != labels:
            raise ValueError(f"{pair['pair_id']}: metadata contrast and reference labels differ.")
        if decisive.get("numeric_target") is None or not decisive.get("measurements"):
            raise ValueError(f"{pair['pair_id']}: metadata comparisons require numeric observations and a target.")
    elif mixed:
        base_ref = pair.get("base_case_id", decisive["id"] if base is None else None)
        if kind not in ("label-preserving", "invalid-to-insufficient") or base_ref != decisive["id"]:
            raise ValueError(f"{pair['pair_id']}: invalid contrast or base-case reference.")
        if kind == "label-preserving" and (decisive != base or decisive["gold"] != alternate["gold"]):
            raise ValueError(f"{pair['pair_id']}: control must retain a frozen base and gold.")
        if kind == "invalid-to-insufficient" and labels != ["invalid", "insufficient"]:
            raise ValueError(f"{pair['pair_id']}: expected a proved mismatch and an unresolved alternate.")
        if base is not None and decisive != base:
            if not pair.get("base_normalized") or not pair.get("normalization_details"):
                raise ValueError(f"{pair['pair_id']}: shared base alterations require a normalization record.")
            if any(decisive.get(key) != base.get(key) for key in fixed):
                raise ValueError(f"{pair['pair_id']}: normalization changed a fixed task field.")
    elif decisive != base or labels != ["valid", "insufficient"]:
        raise ValueError(f"{pair['pair_id']}: expected a valid frozen base and an unresolved alternate.")
    aa, bb = decisive["evidence"], alternate["evidence"]
    changed = [a["id"] for a, b in zip(aa, bb) if a != b]
    if (
        [a["id"] for a in aa] != [b["id"] for b in bb] or len(changed) != 1
        or set(changed) != set(pair["changed_evidence_ids"])
    ):
        raise ValueError(f"{pair['pair_id']}: expected one documented change in aligned evidence excerpts.")
    for a, b in zip(aa, bb):
        if a["id"] in changed and a["text"] == b["text"]:
            raise ValueError(f"{pair['pair_id']}: only provenance changed, with no visible intervention.")
    if kind == "label-preserving":
        accepted = set(decisive["gold"].get("optional_evidence_ids", [])).union(*decisive["gold"]["required_evidence_groups"])
        if accepted.intersection(changed):
            raise ValueError(f"{pair['pair_id']}: control changed an excerpt accepted as support.")
    ma, mb = decisive["measurements"], alternate["measurements"]
    if [(m["id"], m["evidence_id"]) for m in ma] != [(m["id"], m["evidence_id"]) for m in mb]:
        raise ValueError(f"{pair['pair_id']}: measurement aliases or linked evidence changed.")
    if any(a != b and a["evidence_id"] not in changed for a, b in zip(ma, mb)):
        raise ValueError(f"{pair['pair_id']}: modified measurement does not link to changed evidence.")
    if metadata_only:
        first, second = next((a, b) for a, b in zip(aa, bb) if a != b)
        same_provenance = {k: v for k, v in first.items() if k != "text"} == {
            k: v for k, v in second.items() if k != "text"}
        if (ma != mb or any(m["evidence_id"] in changed for m in ma) or not same_provenance
                or any(char.isdigit() for item in (first, second) for char in item["text"])):
            raise ValueError(f"{pair['pair_id']}: keep all measurements and source links fixed and swap text without digits.")
    for case in (decisive, alternate):
        gold = case["gold"]
        answer = {
            "verdict": gold["verdict"], "repair": gold["repair"],
            "evidence_ids": sorted({group[0] for group in gold["required_evidence_groups"]}),
        }
        if case.get("numeric_target") is not None:
            answer["result"] = float(gold["numeric_result"]["value"]) if gold.get("numeric_result") else None
        if not score(case, answer)["strict_pass"]:
            raise ValueError(f"{pair['pair_id']}: a reference answer fails the production scorer.")
        answer["evidence_ids"] = [row["id"] for row in case["evidence"]]
        if score(case, answer)["strict_pass"]:
            raise ValueError(f"{pair['pair_id']}: cite-all succeeded.")


def prepare(pair_paths, holdout, output, seed, mixed=False, *, metadata_only=False, review_notes=(),
            metadata_revision=1):
    originals = {}
    if metadata_only:
        if not review_notes:
            raise ValueError("Record reviewed source excerpts and countermodels before sealing metadata comparisons.")
    else:
        if holdout is None:
            raise ValueError("This comparison requires a holdout freeze.")
        manifest = json.loads(holdout.read_text(encoding="utf-8"))
        for path, expected in manifest["files"].items():
            if sha256(Path(path).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Holdout file changed after freeze: {path}.")
        originals = {c["id"]: c for c in load_cases([Path(path) for path in manifest["files"]])}
    pairs = [pair for path in pair_paths for pair in read_jsonl(path)]
    if len(pairs) < 2 or len({pair["pair_id"] for pair in pairs}) != len(pairs):
        raise ValueError("Expected at least two uniquely identified evidence pairs.")
    if len({p["with_decisive_evidence"]["id"] for p in pairs}) != len(pairs):
        raise ValueError("A base case may appear in just one evidence pair.")
    strata = defaultdict(list)
    for pair in pairs:
        verify_pair(pair, originals, mixed, metadata_only)
        contrast = pair.get("contrast", "valid-to-insufficient")
        if metadata_only and contrast == "label-preserving":
            contrast += "-" + pair["with_decisive_evidence"]["gold"]["verdict"]
        strata[contrast].append(pair)
    randomizer = random.Random(seed)
    if metadata_only:
        if len({p["with_decisive_evidence"]["family"] for p in pairs}) != len(pairs):
            raise ValueError("Metadata comparisons allow one pair per statistical product.")
        assignment = []
        for group in strata.values():
            randomizer.shuffle(group)
            offset = randomizer.randrange(2)
            assignment.extend((pair, (index + offset) % 2 == 0) for index, pair in enumerate(group))
        randomizer.shuffle(assignment)
        pairs, assign = zip(*assignment)
    elif mixed:
        sizes = {kind: len(items) for kind, items in strata.items()}
        if sizes != {"invalid-to-insufficient": 12, "label-preserving": 12}:
            raise ValueError(f"Expected 12 mismatch flips and 12 sham controls, got {sizes}.")
        for kind, items in strata.items():
            if len({pair["with_decisive_evidence"]["family"] for pair in items}) != 12:
                raise ValueError(f"{kind}: expected one case per source product.")
        matched_products = [{p["with_decisive_evidence"]["family"] for p in items} for items in strata.values()]
        if matched_products[0] != matched_products[1]:
            raise ValueError("Mixed evidence flips and shams must use the same set of source products.")
        assignments = []
        for items in strata.values():
            randomizer.shuffle(items)
            assignments.extend((pair, i < len(items) // 2) for i, pair in enumerate(items))
        by_id = {pair["with_decisive_evidence"]["id"]: (pair, side) for pair, side in assignments}
        common_order = interleave([pair["with_decisive_evidence"] for pair, _ in assignments], 6, seed + 1)
        pairs, assign = zip(*(by_id[case["id"]] for case in common_order))
    else:
        randomizer.shuffle(pairs)
        assign = [True] * (len(pairs) // 2) + [False] * (len(pairs) - len(pairs) // 2)
        randomizer.shuffle(assign)
    output.mkdir(parents=True, exist_ok=False)
    for name, left in ("a", True), ("b", False):
        cases = [p["with_decisive_evidence" if side == left else "without_decisive_evidence"]
                 for p, side in zip(pairs, assign)]
        (output / f"arm-{name}.jsonl").write_text(
            "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases), encoding="utf-8",
        )
    a, b = (load_cases([output / f"arm-{letter}.jsonl"]) for letter in ("a", "b"))
    batch = 1 if metadata_only else 6
    hashes = {}
    for arm, values in {"a": a, "b": b}.items():
        hashes[arm] = {
            view: [sha256(prompt_for_batch(values[i:i + batch], view, opaque_case_ids=True,
                                            verdict_only=True).encode()).hexdigest()
                   for i in range(0, len(values), batch)]
            for view in ("full", "question-only")
        }
    if hashes["a"]["question-only"] != hashes["b"]["question-only"]:
        raise ValueError("Question-only input differs between intervention arms.")
    version = (f"scb-v3-evidence-metadata-v{metadata_revision}" if metadata_only else
               "scb-v3-evidence-mixed-v2" if mixed else "scb-v3-evidence-valid-to-insufficient-v1")
    result = {
        "version": version,
        "sealed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "no_shared_product_in_batch": mixed or metadata_only,
        "source_freeze_sha256": sha256(holdout.read_bytes()).hexdigest() if holdout else None,
        "pair_specification_sha256": {str(path): sha256(path.read_bytes()).hexdigest() for path in pair_paths},
        "seed_used_to_order_pairs_and_balance_display_arms": seed,
        "runner_seed": None,
        "batch_size": batch, "pair_count": len(pairs),
        "pairs_by_family": dict(Counter(case["family"] for case in a)),
        "file_sha256": {name: sha256((output / f"arm-{name}.jsonl").read_bytes()).hexdigest() for name in ("a", "b")},
        "prompt_sha256": hashes,
        "pair_provenance": [
            {"pair_id": pair["pair_id"], "case_id": pair["with_decisive_evidence"]["id"],
             "decisive_arm": "a" if side else "b", "changed": pair["changed_evidence_ids"],
             "rationale": pair["rationale"], "contrast": pair.get("contrast", "valid-to-insufficient"),
             "base_normalized": pair.get("base_normalized", False),
             "normalization_details": pair.get("normalization_details")}
            for pair, side in zip(pairs, assign)
        ],
    }
    if review_notes:
        result["review_note_sha256"] = {str(path): sha256(path.read_bytes()).hexdigest() for path in review_notes}
    write_json(output / "freeze.json", result)
    return {k: result[k] for k in ("pair_count", "pairs_by_family", "file_sha256")}


def checked(run, cases, manifest, arm, view, model):
    config, rows = _config_and_rows(run)
    expected = {
        "view": view, "case_ids": [c["id"] for c in cases], "batch_size": manifest["batch_size"],
        "prompt_protocol": "measurements-v4-opaque-ids-matched-verdict-v3", "seed": None,
        "backend": "codex", "numeric_mode": "direct", "model": MODELS[model], "effort": "low",
    }
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError(f"{run.name}: incompatible paired condition.")
    if list(config["source_hashes"].values()) != [manifest["file_sha256"][arm]]:
        raise ValueError(f"{run.name}: run dataset hash differs from pair freeze.")
    verify_records(run, cases, rows, f"verdict-{view}", manifest["batch_size"], manifest["prompt_sha256"][arm][view],
                   model=MODELS[model], effort=expected["effort"])
    return rows


def wilson(correct, total):
    if total == 0:
        return None
    z = 1.959963984540054
    rate = correct / total
    denominator = 1 + z*z / total
    midpoint = (rate + z*z / (2 * total)) / denominator
    radius = z / denominator * sqrt(rate * (1 - rate) / total + z*z / (4 * total * total))
    return [max(0, midpoint - radius), min(1, midpoint + radius)]


def score_pairs(provenance, a, b, q, by_id_a, by_id_b, omit=()):
    counts = Counter(dict.fromkeys((
        "scored_pairs", "missing_or_transport_pairs", "question_scored_pairs", "common_triplets",
        "full_both_correct", "full_per_arm_correct",
        "question_both_correct", "question_per_arm_correct", "full_all_parse_failures",
        "question_parse_failures", "decisive_arm_correct", "alternate_arm_correct",
        "same_prediction_both_arms", "different_predictions_both_parsed", "reverse_label_flip",
    ), 0))
    transitions = defaultdict(Counter)
    coverage = {arm: Counter() for arm in ("decisive", "alternate", "question")}
    for row in provenance:
        cid = row["case_id"]
        if cid in omit:
            continue
        decisive, alternate = (a, b) if row["decisive_arm"] == "a" else (b, a)
        p, s, t = (arm.get(cid) for arm in (decisive, alternate, q))
        for name, item in zip(coverage, (p, s, t)):
            c = coverage[name]
            c["planned"] += 1
            if item is None:
                c["missing"] += 1
            elif "execution_error" in item:
                c["transport_failed"] += 1
            else:
                c["evaluated"] += 1
                c["parse_failed"] += "parse_error" in item
                c["format_failed"] += not item["score"]["checks"]["format"]
        golds = [d[cid]["gold"]["verdict"] for d in (by_id_a, by_id_b)]
        if t is not None and "execution_error" not in t:
            q_hits = sum(t["score"]["predicted_verdict"] == gold for gold in golds)
            counts["question_scored_pairs"] += 1
            counts["question_both_correct"] += q_hits == 2
            counts["question_per_arm_correct"] += q_hits
            counts["question_parse_failures"] += "parse_error" in t
        if any(item is None or "execution_error" in item for item in (p, s)):
            counts["missing_or_transport_pairs"] += 1
            continue
        d_ok, a_ok = (item["score"]["checks"]["verdict"] for item in (p, s))
        d_guess, a_guess = (item["score"]["predicted_verdict"] for item in (p, s))
        d_gold, a_gold = golds if row["decisive_arm"] == "a" else reversed(golds)
        transitions[d_guess][a_guess] += 1
        counts["scored_pairs"] += 1
        counts["common_triplets"] += t is not None and "execution_error" not in t
        counts["full_both_correct"] += d_ok and a_ok
        counts["full_per_arm_correct"] += d_ok + a_ok
        counts["full_all_parse_failures"] += sum("parse_error" in r for r in (p, s))
        counts["decisive_arm_correct"] += d_ok
        counts["alternate_arm_correct"] += a_ok
        counts["same_prediction_both_arms"] += d_guess == a_guess and d_guess != "unparsed"
        counts["different_predictions_both_parsed"] += d_guess != a_guess and "unparsed" not in (d_guess, a_guess)
        counts["reverse_label_flip"] += d_gold != a_gold and (d_guess, a_guess) == (a_gold, d_gold)
    return {
        **counts, "full_both_correct_wilson_95": wilson(counts["full_both_correct"], counts["scored_pairs"]),
        "arms": coverage, "decisive_to_alternate_confusion": dict(transitions),
    }


def compare_product_controls(provenance, a, b, cases, omit=()):
    products = defaultdict(dict)
    for record in provenance:
        cid = record["case_id"]
        if cid in omit:
            continue
        rows = (a.get(cid), b.get(cid))
        if any(row is None or "execution_error" in row for row in rows):
            continue
        product = cases[cid]["family"]
        x, y = (row["score"]["predicted_verdict"] for row in rows)
        both_correct = all(row["score"]["checks"]["verdict"] for row in rows)
        switched = x != y and "unparsed" not in (x, y)
        products[product][record["contrast"]] = {
            "correct": both_correct, "switched": switched, "numeric_target_present": cases[cid].get("numeric_target") is not None,
            "fully_parsed": "unparsed" not in (x, y),
        }
    full = [p for p in products.values() if len(p) == 2]
    readable = {key: p for key, p in products.items() if len(p) == 2 and all(r["fully_parsed"] for r in p.values())}
    signal = {key: [int(p["invalid-to-insufficient"]["correct"]) - int(p["label-preserving"]["switched"])]
              for key, p in readable.items()}
    return {
        "paired_products_with_all_replies": len(full), "paired_products_with_two_parsed_pairs": len(readable),
        "both_pairs_correct": sum(all(row["correct"] for row in p.values()) for p in full),
        "correct_flip_minus_spurious_sham_flip": sum(vals[0] for vals in signal.values()) / len(signal) if signal else None,
        "paired_product_interval_95": _interval(signal, 5000, 113),
    }


def metadata_control_summary(strata):
    flips = strata["invalid-to-insufficient"]
    shams = [counts for label, counts in strata.items() if label.startswith("label-preserving-")]
    sham_planned = sum(counts["planned_pairs"] for counts in shams)
    sham_both_correct = sum(counts["full_both_correct"] for counts in shams)
    sham_false_flip = sum(counts["different_predictions_both_parsed"] for counts in shams)
    sham_both_parsed = sham_false_flip + sum(counts["same_prediction_both_arms"] for counts in shams)
    return {
        "correct_flip": {"count": flips["full_both_correct"], "planned": flips["planned_pairs"],
                         "both_replied": flips["scored_pairs"],
                         "product_wilson_95_on_both_replied": flips["full_both_correct_wilson_95"]},
        "sham_both_correct": {"count": sham_both_correct, "planned": sham_planned},
        "sham_false_flip": {"count": sham_false_flip, "planned": sham_planned, "both_parsed": sham_both_parsed,
                            "product_wilson_95_on_both_parsed": wilson(sham_false_flip, sham_both_parsed)},
    }


def read_frozen(directory):
    manifest = json.loads((directory / "freeze.json").read_text(encoding="utf-8"))
    for name, digest in manifest["file_sha256"].items():
        if sha256((directory / f"arm-{name}.jsonl").read_bytes()).hexdigest() != digest:
            raise ValueError(f"Arm {name} changed after freeze.")
    return manifest


def launch(directory, cap, parallel_conditions, models=None):
    manifest = read_frozen(directory)
    if manifest.get("version") not in (
        "scb-v3-evidence-mixed-v2", "scb-v3-evidence-metadata-v1", "scb-v3-evidence-metadata-v2",
    ):
        raise ValueError("Launch requires a product-isolated evidence matrix.")
    for path, digest in manifest.get("review_note_sha256", {}).items():
        if sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Reviewed protocol or audit note changed after freeze: {path}.")
    args_common = ["--backend", "codex", "--opaque-case-ids", "--numeric-mode", "direct", "--verdict-only",
                   "--effort", "low", "--workers", "1", "--timeout", "270", "--batch-size", str(manifest["batch_size"])]
    plans = {}
    for alias in models if models is not None else MODELS:
        for name, arm, view in (("full-a", "a", "full"), ("full-b", "b", "full"), ("question-only", "a", "question-only")):
            paths = [directory / f"arm-{arm}.jsonl"]
            data = load_cases(paths)
            batch = manifest["batch_size"]
            for offset in range(0, len(data), batch):
                group = data[offset:offset + batch]
                if len({case["family"] for case in group}) != len(group):
                    raise ValueError(f"{name}: batch {offset // batch + 1} shares a source product.")
            hashes = [sha256(prompt_for_batch(data[i:i + batch], view, opaque_case_ids=True,
                                              verdict_only=True).encode()).hexdigest()
                      for i in range(0, len(data), batch)]
            if hashes != manifest["prompt_sha256"][arm][view]:
                raise ValueError(f"Rendered prompt does not match the freeze for {name}.")
            options = [*args_common, "--model", MODELS[alias], "--view", view, "--data", str(paths[0])]
            plans[f"{alias}-{name}"] = len(hashes), options
    provenance = {
        "freeze_sha256": sha256((directory / "freeze.json").read_bytes()).hexdigest(),
        "runner_sha256": {str(p): sha256(p.read_bytes()).hexdigest() for p in (
            Path("comparison_bench") / name for name in ("dataset.py", "__main__.py", "metrics.py", "models.py", "transport.py")
        )},
        "conditions": {name: {"batches": n, "runner_arguments": args} for name, (n, args) in plans.items()},
    }
    runtime = directory / "runtime-protocol.json"
    if runtime.exists():
        if json.loads(runtime.read_text(encoding="utf-8")) != provenance:
            raise ValueError("Runtime protocol or sealed runner files changed after the first launch.")
    else:
        with runtime.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(provenance, indent=2) + "\n")
    return execute_conditions(directory, cap, parallel_conditions, plans)


def report(directory, omit=()):
    manifest = read_frozen(directory)
    original_a, original_b = (load_cases([directory / f"arm-{name}.jsonl"]) for name in ("a", "b"))
    by_id_a, by_id_b = ({c["id"]: c for c in arm} for arm in (original_a, original_b))
    if set(omit).difference(by_id_a):
        raise ValueError("Requested sensitivity exclusion is absent from the paired cohort.")
    result, sensitivity, metadata_controls = {}, {}, {}
    version = manifest["version"]
    mixed = version.startswith("scb-v3-evidence-mixed-")
    by_contrast = mixed or version.startswith("scb-v3-evidence-metadata-")
    groups = defaultdict(list)
    for record in manifest["pair_provenance"]:
        contrast = record.get("contrast", "valid-to-insufficient")
        if not mixed and by_contrast and contrast == "label-preserving":
            contrast += "-" + by_id_a[record["case_id"]]["gold"]["verdict"]
        groups[contrast].append(record)
    for model in ("luna", "sol61", "sol62"):
        slots = [(directory / f"{model}-{name}", arm, view, data) for name, arm, view, data in (
            ("full-a", "a", "full", original_a), ("full-b", "b", "full", original_b),
            ("question-only", "a", "question-only", original_a),
        )]
        with ExitStack() as locks:
            arms = []
            for path, arm, view, data in slots:
                ready = (path / "summary.json").is_file() and locks.enter_context(read_idle_run(path))
                arms.append(checked(path, data, manifest, arm, view, model) if ready else {})
            if not any(arms):
                continue
        counts = {kind: score_pairs(data, *arms, by_id_a, by_id_b) for kind, data in groups.items()}
        result[model] = counts if by_contrast else next(iter(counts.values()))
        if mixed:
            counts["paired_product_controls"] = compare_product_controls(manifest["pair_provenance"], *arms[:2], by_id_a)
        if version == "scb-v3-evidence-metadata-v2":
            metadata_controls[model] = metadata_control_summary(counts)
        if omit:
            counts = {kind: score_pairs(data, *arms, by_id_a, by_id_b, omit) for kind, data in groups.items()}
            if mixed:
                counts["paired_product_controls"] = compare_product_controls(manifest["pair_provenance"], *arms[:2], by_id_a, omit)
            sensitivity[model] = counts if by_contrast else next(iter(counts.values()))
    summary = {"planned_pairs": manifest["pair_count"], "question_baseline": "One prediction reused in both arms. Different gold labels imply at most one correct.", "models": result}
    if by_contrast:
        summary["planned_pairs_by_contrast"] = {kind: len(data) for kind, data in groups.items()}
    if metadata_controls:
        summary["metadata_controls_by_model"] = metadata_controls
    if omit:
        summary["exclusion_sensitivity"] = {"omitted_ids": list(omit), "models": sensitivity}
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    freeze = command.add_parser("prepare")
    freeze.add_argument("--pairs", nargs="+", required=True, type=Path)
    freeze.add_argument("--holdout", type=Path)
    freeze.add_argument("--output", type=Path, required=True)
    freeze.add_argument("--seed", type=int, default=2026121305)
    protocol = freeze.add_mutually_exclusive_group()
    protocol.add_argument("--mixed", action="store_true")
    protocol.add_argument("--metadata-only", action="store_true")
    freeze.add_argument("--metadata-revision", type=int, choices=(1, 2), default=1)
    freeze.add_argument("--review-notes", nargs="+", type=Path, default=[])
    view = command.add_parser("report")
    view.add_argument("directory", type=Path)
    view.add_argument("--sensitivity-omit", action="append", default=[])
    execute = command.add_parser("run")
    execute.add_argument("directory", type=Path)
    execute.add_argument("--pro-cap", type=int, required=True)
    execute.add_argument("--parallel-conditions", type=int, default=2, choices=(1, 2, 3))
    execute.add_argument("--models", nargs="+", choices=tuple(MODELS), default=None)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            if args.metadata_revision != 1 and not args.metadata_only:
                parser.error("A metadata revision requires --metadata-only.")
            answer = prepare(args.pairs, args.holdout, args.output, args.seed, args.mixed,
                             metadata_only=args.metadata_only, review_notes=args.review_notes,
                             metadata_revision=args.metadata_revision)
        elif args.command == "run":
            if args.models and len(set(args.models)) != len(args.models):
                parser.error("Specify each model at most once.")
            answer = launch(args.directory, args.pro_cap, args.parallel_conditions, args.models)
        else:
            answer = report(args.directory, args.sensitivity_omit)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(answer, indent=2), flush=True)
    if args.command == "run" and any(answer.values()):
        raise SystemExit(1)
