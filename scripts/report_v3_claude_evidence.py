"""Verify and replay Claude Desktop's frozen V3 mixed-evidence verdict-only experiment."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shlex
import sys

sys.dont_write_bytecode = True

from import_claude_delivery import checked_member, decode_json, import_delivery, make_study_context, safe_id
from publish_v3_claude_evidence import EXCHANGE, STUDY
from report_v3_direct_coverage import Cohort, Observation, claude_coverage
from report_v3_direct_pairs import correct
from report_v3_qwen_evidence import CONTRASTS, IDS, verified_inputs
from v3_evidence_pairs import score_pairs


MODEL = "claude-sonnet-5-5"
MODELS = (MODEL, "claude-opus-5-5")
INTERFACE = "claude_code_desktop_subagent"
MISSING = Observation("unsubmitted")


def contexts(exchange, specifications):
    for arm, source in specifications.items():
        directory = STUDY / "claude-studies" / arm
        config, batches, manifest_hash, *scorers = make_study_context(directory, exchange, source["version"])
        if (config != source["config"] or manifest_hash != source["manifest_sha256"]
                or config.get("score_view") != "question-only" or list(batches) != list(IDS)):
            raise ValueError(f"{arm}: the importer does not match the frozen verdict-only ingress.")
        freeze_hash = source["manifest"]["official_freeze_hash"]
        freeze = decode_json(checked_member(directory, "freeze.json", freeze_hash))
        yield Cohort(directory, arm, source["version"], freeze, freeze_hash,
                     source["manifest"], manifest_hash, config, batches, tuple(scorers))


def planning_commands(exchange, cohort, prefix, model=MODEL):
    command_id = safe_id(f"{prefix}-{cohort.name}", "command ID")
    dispatch = ["python3", "-B", "scripts/dispatch_claude_round.py", str(exchange),
                "--command-id", command_id, "--spec-version", cohort.version, "--model-id", model,
                "--view", cohort.config["view"], "--interface", INTERFACE, "--batch-ids", *IDS]
    verify = ["python3", "-B", "scripts/import_claude_delivery.py", str(exchange), model,
              command_id, "--study", str(cohort.directory), "--spec-version", cohort.version,
              "--command-id", command_id, "--verify-only"]
    return {"command_id": command_id, "authorized_batch_ids": list(IDS),
            "dispatch_shell": shlex.join(dispatch), "verify_only_shell": shlex.join(verify),
            "verify_run_id_rule": "Substitute the run_id from COMPLETE.json if different from the command ID.",
            "authorized_import_shell": shlex.join(verify[:-1])}


def adapt_rows(cohort, condition):
    rows = {}
    score = cohort.scorers[3]
    for case in cohort.cases:
        cid = case["id"]
        item = condition.rows.get(cid, MISSING)
        if item.state == "unsubmitted":
            continue
        grade = item.grade if item.grade is not None else score(case, None, "question-only")
        row = {"score": grade}
        if not item.returned or item.state == "transport_failure":
            row["execution_error"] = item.state
        elif item.state != "parsed":
            row["parse_error"] = item.state
        rows[cid] = row
    return rows


def arm_report(cohort, condition, exchange, model=MODEL):
    items = [condition.rows.get(case["id"], MISSING) for case in cohort.cases]
    states = Counter(item.state for item in items)
    unimported = []
    for run_id in condition.provenance["completed_deliveries_awaiting_import"]:
        # Verify-only returns before the importer creates a destination or archives any score.
        check = import_delivery(exchange, cohort.directory, model, run_id,
                                cohort.directory / "claude-imports", verify_only=True, version=cohort.version)
        if check["route"] != "subagent":
            raise ValueError(f"{cohort.name}/{run_id}: unexpected provider route.")
        unimported.append({"run_id": run_id, **check})
    return {
        "spec_version": cohort.version, "manifest_sha256": cohort.manifest_hash, "overlay_freeze_sha256": cohort.freeze_hash,
        "view": cohort.config["view"], "scoring": "verdict-only",
        "planned_cases": len(items), "planned_batches": list(cohort.batches), "selected_batches": sorted(condition.batches),
        "missing_selected_batches": sorted(set(cohort.batches) - condition.batches.keys()),
        "attempt_states_including_history": dict(condition.attempts),
        "case_states": dict(sorted(states.items())),
        "returned_cases": sum(item.returned for item in items),
        "nonempty_returned_cases": sum(item.nonempty_text for item in items), "parsed_cases": states["parsed"],
        "format_failures_after_parse": sum(item.grade is not None and not item.grade["checks"]["format"] for item in items),
        "strict_verdict_correct": sum(correct(item, "verdict") for item in items),
        "batches_with_envelope_errors": sum(batch["envelope_error"] for batch in condition.batches.values()),
        "verified_imports": condition.provenance["imports"],
        "verified_complete_awaiting_import": unimported,
        "selected_batch_details": condition.batches,
    }


def report(exchange, prefix=None, *, model=MODEL):
    if model not in MODELS:
        raise ValueError(f"Unknown Claude Desktop model: {model}.")
    freeze, arms, specifications, proof = verified_inputs(exchange)
    result = {
        "model": model, "route": "claude_desktop_subagent_exploratory", "formal_pairing_eligible": False,
        "closed_tool_policy_verified": False, "new_dispatches": 0, "input_proof": proof,
        "arms": {}, "interpretation": "Desktop uses a tool-mediated prompt read and response handback. "
                                     "The wrapper is retained and actual sampling settings are unverified.",
    }
    rows = {}
    for cohort in contexts(exchange, specifications):
        condition = claude_coverage(cohort, exchange, model)
        rows[cohort.name] = adapt_rows(cohort, condition)
        result["arms"][cohort.name] = arm_report(cohort, condition, exchange, model)
        if prefix is not None:
            result["arms"][cohort.name]["commands_for_authorized_operator"] = planning_commands(exchange, cohort, prefix, model)
    a, b = ({case["id"]: case for case in arms[letter]} for letter in ("a", "b"))
    result["contrast_results"] = {}
    for kind, planned in CONTRASTS.items():
        provenance = [row for row in freeze["pair_provenance"] if row["contrast"] == kind]
        grades = score_pairs(provenance, rows["full-a"], rows["full-b"], rows["question-only"], a, b)
        primary = {"correct_directional_flips": grades["full_both_correct"]} if kind == "invalid-to-insufficient" else {
            "same_label_predictions": grades["same_prediction_both_arms"],
            "both_correct_same_label": grades["full_both_correct"],
        }
        covered = grades["common_triplets"]
        result["contrast_results"][kind] = {
            "planned": planned, "coverage_status": "complete" if covered == planned else "partial" if covered else "no_complete_triplets",
            "primary_endpoints": primary, **grades,
        }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog="This tool never dispatches, imports, or invokes any model.")
    parser.add_argument("--exchange", type=Path, default=EXCHANGE)
    parser.add_argument("--model", choices=MODELS, default=MODEL, help="Archived Claude Desktop model to replay.")
    parser.add_argument("--command-prefix", help="Also print example commands for the authorized operator.")
    args = parser.parse_args(argv)
    try:
        result = report(args.exchange.resolve(), args.command_prefix, model=args.model)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
