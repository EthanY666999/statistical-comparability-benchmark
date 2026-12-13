"""Publish and replay the locked V3 singleton metadata evidence intervention."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import shlex
import sys

sys.dont_write_bytecode = True

from import_claude_delivery import checked_member, decode_json, digest, member, require
from publish_evaluation_spec import PROJECT, encode, write_fixed
from publish_v3_claude_evidence import CONDITIONS, EXCHANGE, write_spec
from report_neutral_v3 import read_idle_run, verify_configuration
from report_ai_galaxy import archive_batch, cost_record, json_artifact
from report_v3_qwen_evidence import ATTEMPT_ARTIFACTS
from v3_evidence_pairs import checked, read_frozen, score_pairs, verify_pair
from comparison_bench.dataset import load_cases, prompt_for_batch
from comparison_bench.metrics import score
from comparison_bench.transport import parse_answer
from run_ai_galaxy import URL


STUDY = PROJECT / "runs" / "comparison-v3-evidence-metadata"
RUN = PROJECT / "runs" / "comparison-v3-deepseek-evidence-metadata"
MODEL = "deepseek-v4.1-flash-1017"
VERSION = "scb-v3-evidence-metadata-v1"
SHAPE = "singleton-verdict"
CAP = 16384
EFFORT = "low"
PAIRS = 16
IDS = tuple(f"{i:03d}" for i in range(1, PAIRS + 1))
GPT = ("luna", "sol61", "sol62")
FREEZE_SHA256 = "f21fc36685fe76d892b2f1d963e9cb177ed93837a3a1ed98af8fbeaf37d9b29f"
RUNTIME_SHA256 = "db47591e7d836ee245c93584f8cd08032b45eef114fb8787a3cecd192f7ddaeb"
SOL62_MODEL = "gpt-6.2-sol"


@dataclass(frozen=True)
class FrozenStudy:
    source: Path
    output: Path
    version: str
    freeze_sha: str
    runtime_sha: str


V1 = FrozenStudy(STUDY, RUN, VERSION, FREEZE_SHA256, RUNTIME_SHA256)
V2 = FrozenStudy(
    PROJECT / "runs" / "comparison-v3-evidence-metadata-new-16",
    PROJECT / "runs" / "comparison-v3-deepseek-evidence-metadata-v2",
    "scb-v3-evidence-metadata-v2",
    "0efa400a5a83957df4019f85a36486e0668ecbcbfecec1e119498cd4f11444f3",
    "06eeb188a0dd304d5051a60597f2a24e463ea5beac2a4942c273f3229616196c",
)


def validate_pairs(freeze, arms):
    sources = {}
    for relative, expected in freeze["pair_specification_sha256"].items():
        raw = checked_member(PROJECT, relative, expected)
        for line in raw.splitlines():
            if line.strip():
                pair = decode_json(line)
                key = pair["pair_id"]
                require(key not in sources, f"Repeated source pair {key}.")
                verify_pair(pair, {}, metadata_only=True)
                sources[key] = pair
    provenance = freeze["pair_provenance"]
    require(len(sources) == len(provenance) == PAIRS
            and {row["pair_id"] for row in provenance} == sources.keys(),
            "Frozen metadata pair membership differs.")
    require(len(arms["a"]) == len(arms["b"]) == PAIRS
            and all(len({case["family"] for case in rows}) == PAIRS for rows in arms.values()),
            "Expected 16 singleton cases from distinct products per arm.")
    for index, row in enumerate(provenance):
        key, side = row["pair_id"], row["decisive_arm"]
        pair = sources[key]
        require(side in arms and row["contrast"] == pair["contrast"] and row["changed"] == pair["changed_evidence_ids"],
                f"Frozen pair contrast or sidedness differs for {key}.")
        other = "b" if side == "a" else "a"
        require(arms[side][index] == pair["with_decisive_evidence"]
                and arms[other][index] == pair["without_decisive_evidence"]
                and arms[side][index]["id"] == row["case_id"],
                f"Frozen pair content differs for {key}.")


def verify_sol62_archive(study, name, cases, arm, view, freeze, prompts, require_complete):
    """Check immutable GPT calls as they arrive and replay the completed archive under a shared lock."""
    folder = study / name
    allowed = {f"call-{bid}.json" for bid in IDS}
    require(all(path.name in allowed for path in folder.glob("call-*.json")),
            f"Unexpected singleton batch in {folder}.")
    try:
        _, config = json_artifact(study, f"{name}/config.json")
    except FileNotFoundError:
        config = None
    if config is not None:
        source_path = (study / f"arm-{arm}.jsonl").relative_to(PROJECT).as_posix()
        verify_configuration(config, {source_path: freeze["file_sha256"][arm]}, cases, SOL62_MODEL, None,
                             f"verdict-{view}", EFFORT, 1)
        require((config.get("expected_batches"), config.get("workers"), config.get("timeout_seconds"),
                 config.get("local_output_token_cap")) == (PAIRS, 1, 270, None),
                f"GPT singleton execution settings differ for {name}.")

    matched = []
    for batch_id, case in zip(IDS, cases):
        try:
            _, raw = json_artifact(study, f"{name}/call-{batch_id}.json")
        except FileNotFoundError:
            continue
        require(config is not None and raw["call_id"] == f"{config['run_id']}-{batch_id}"
                and raw["backend"] == "codex" and raw["cases"] == [case["id"]]
                and raw["prompt"].encode("utf-8") == prompts[f"batches/{batch_id}.prompt.txt"],
                f"GPT original prompt, case mapping or request identity differs at {name}/{batch_id}.")
        if not raw.get("execution_error"):
            metadata = raw.get("model_metadata", {})
            require((metadata.get("model"), metadata.get("effort")) == (SOL62_MODEL, EFFORT),
                    f"GPT model or reasoning request differs at {name}/{batch_id}.")
        matched.append(batch_id)

    replayed = False
    if len(matched) == PAIRS:
        with read_idle_run(folder) as idle:
            if idle:
                graded = checked(folder, cases, freeze, arm, view, "sol62")
                require(len(graded) == PAIRS, f"GPT archive coverage differs for {name}.")
                replayed = True
    if replayed:
        status = "complete_verified"
    elif len(matched) == PAIRS:
        status = "all_prompts_matched_replay_pending"
    elif matched:
        status = "partial_verified"
    else:
        status = "not_yet_archived"
    require(not require_complete or replayed,
            f"{name}: Sol 6.2 archive is {status} ({len(matched)}/{PAIRS} prompts matched).")
    return {"state": status, "expected_prompts": PAIRS, "matched_batch_ids": matched,
            "config_verified": config is not None}


def checked_inputs(study=V1, *, require_sol62_match=False):
    checked_member(study.source, "freeze.json", study.freeze_sha)
    runtime = decode_json(checked_member(study.source, "runtime-protocol.json", study.runtime_sha))
    freeze = read_frozen(study.source)
    require(freeze["version"] == study.version and (freeze["pair_count"], freeze["batch_size"], freeze["runner_seed"])
            == (PAIRS, 1, None) and freeze["no_shared_product_in_batch"] and runtime["freeze_sha256"] == study.freeze_sha,
            "Frozen metadata pair protocol differs.")
    for path, expected in {**runtime["runner_sha256"], **freeze["review_note_sha256"]}.items():
        checked_member(PROJECT, path, expected)
    arms = {arm: load_cases([study.source / f"arm-{arm}.jsonl"]) for arm in ("a", "b")}
    validate_pairs(freeze, arms)
    require(freeze["prompt_sha256"]["a"]["question-only"] == freeze["prompt_sha256"]["b"]["question-only"],
            "Frozen question-only digests differ by display arm.")

    specs = {}
    historical = study.version == VERSION
    aliases = GPT if historical else ("sol62",)
    for condition, (arm, view) in CONDITIONS.items():
        prompts, public_batches, private_batches = {}, [], []
        version = f"{study.version}-{condition}-{PAIRS}-singleton-direct"
        config_names = [f"{alias}-{condition}" for alias in aliases]
        for alias, name in zip(aliases, config_names):
            require(runtime["conditions"][name]["batches"] == PAIRS,
                    f"Unexpected frozen singleton count for {name}.")
            if historical:
                graded = checked(study.source / name, arms[arm], freeze, arm, view, alias)
                require(len(graded) == PAIRS, f"Original GPT archive is incomplete for {name}.")

        for index, (batch_id, case) in enumerate(zip(IDS, arms[arm])):
            prompt = prompt_for_batch([case], view, "direct", opaque_case_ids=True, verdict_only=True).encode("utf-8")
            expected = freeze["prompt_sha256"][arm][view][index]
            require(digest(prompt) == expected and b"Return exactly one JSON object containing the case answer." in prompt,
                    f"The frozen singleton prompt differs for {condition}/{batch_id}.")
            if view == "question-only":
                other = prompt_for_batch([arms["b"][index]], view, "direct",
                                         opaque_case_ids=True, verdict_only=True).encode("utf-8")
                require(prompt == other, f"The question-only prompt reveals display arm at {batch_id}.")
            if historical:
                for name in config_names:
                    _, raw = json_artifact(study.source, f"{name}/call-{batch_id}.json")
                    require(raw["prompt"].encode("utf-8") == prompt and raw["cases"] == [case["id"]],
                            f"GPT original prompt or singleton mapping differs at {name}/{batch_id}.")
            path = f"batches/{batch_id}.prompt.txt"
            prompts[path] = prompt
            public_batches.append({"batch_id": batch_id, "prompt_path": path, "prompt_sha256": expected,
                                   "case_positions": [index + 1], "visible_case_ids": []})
            private_batches.append({"batch_id": batch_id, "case_id": case["id"]})

        manifest = {
            "spec_version": version, "view": view, "numeric_mode": "direct", "evaluation_target": "verdict-only",
            "response_shape": SHAPE, "official_freeze_hash": study.freeze_sha,
            "expected_cases": PAIRS, "expected_batches": PAIRS,
            "model_settings": {"batch_size": 1, "tools": [], "reasoning_effort_requested": EFFORT,
                               "model": MODEL, "max_output_tokens_requested": CAP, "stream_requested": False},
            "batches": public_batches,
        }
        manifest_data = encode(manifest)
        mapping = {"spec_version": version, "manifest_sha256": digest(manifest_data),
                   "official_freeze_hash": study.freeze_sha, "response_shape": SHAPE,
                   "source_runtime_protocol_sha256": study.runtime_sha, "source_arm_sha256": freeze["file_sha256"][arm],
                   "batches": private_batches}
        specs[condition] = {"manifest": manifest, "manifest_data": manifest_data, "mapping": encode(mapping),
                            "prompts": prompts, "cases": arms[arm]}
        if not historical:
            specs[condition]["sol62_archive_verification"] = verify_sol62_archive(
                study.source, config_names[0], arms[arm], arm, view, freeze, prompts, require_sol62_match,
            )
    return freeze, arms, specs


def transfer(exchange, run, specs, publish=False):
    proof = {}
    for condition, spec in specs.items():
        manifest = spec["manifest"]
        version = manifest["spec_version"]
        folder = exchange / "spec" / version
        private = f"exchange-mappings/{version}.json"
        files = {**spec["prompts"], "manifest.json": spec["manifest_data"]}
        if publish:
            (run / private).parent.mkdir(parents=True, exist_ok=True)
            write_fixed(run / private, spec["mapping"])
            folder.parent.mkdir(parents=True, exist_ok=True)
            write_spec(folder, files)
        require({path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()} == set(files),
                f"Unexpected published metadata files for {condition}.")
        for path, content in files.items():
            require(member(folder, path) == content, f"Published input differs in {condition}/{path}.")
        require(member(run, private) == spec["mapping"], f"Private singleton mapping differs for {condition}.")
        proof[condition] = {
            "spec_version": version, "spec_directory": str(folder), "manifest_sha256": digest(spec["manifest_data"]),
            "private_mapping_sha256": digest(spec["mapping"]), "prompt_sha256": {
                batch["batch_id"]: batch["prompt_sha256"] for batch in manifest["batches"]},
            "matched_historical_gpt_prompt_copies": PAIRS * len(GPT),
        }
        if "sol62_archive_verification" in spec:
            verification = spec["sol62_archive_verification"]
            proof[condition]["matched_historical_gpt_prompt_copies"] = len(verification["matched_batch_ids"])
            proof[condition]["sol62_archive_verification"] = verification
    return proof


def replay_arm(output, spec):
    manifest = spec["manifest"]
    folder = output / manifest["spec_version"]
    require(not folder.exists() or (folder.is_dir() and all(
        path.is_dir() and path.name in IDS and not path.is_symlink() for path in folder.iterdir())),
        f"Unexpected or repeated metadata attempts in {folder}.")
    rows, archives = {}, []
    for batch, case in zip(manifest["batches"], spec["cases"]):
        batch_id = batch["batch_id"]
        directory = folder / batch_id
        if directory.is_dir():
            files = list(directory.iterdir())
            require(all(path.name in ATTEMPT_ARTIFACTS and path.is_file() and not path.is_symlink() for path in files),
                    f"Unexpected attempt artifact in {directory}.")
            if not files:
                archives.append({"id": batch_id, "state": "pending", "case_count": 1,
                                 "prompt_sha256": batch["prompt_sha256"]})
                continue
        prompt = spec["prompts"][batch["prompt_path"]]
        record, answer = archive_batch(output, folder, MODEL, batch_id, ([case], [], prompt), manifest,
                                       digest(spec["manifest_data"]), parse_answer, CAP, False, EFFORT)
        archives.append(record)
        state = record["state"]
        if state in ("unsubmitted", "pending"):
            continue
        issue = None
        if state in {"transport_failure", "provider_failure", "tool_policy_violation"}:
            issue = state
        elif record.get("returned_model") != MODEL or record.get("response_encoding") != "json":
            issue = "unverified_model_or_response_framing"
        row = {"id": case["id"], "score": score(case, answer if issue is None else None, "question-only")}
        if issue:
            record["scoring_exclusion"] = issue
            row["execution_error"] = issue
        elif state != "evaluated":
            row["parse_error"] = state
        rows[case["id"]] = row
    return rows, archives


def replay(freeze, arms, specs, run):
    output = run / MODEL
    versions = {spec["manifest"]["spec_version"] for spec in specs.values()}
    require(not output.exists() or (output.is_dir() and all(
        path.is_dir() and path.name in versions and not path.is_symlink() for path in output.iterdir())),
        "Unexpected outputs in the isolated DeepSeek metadata route.")
    rows, audits, attempts = {}, {}, []
    for condition, spec in specs.items():
        rows[condition], archives = replay_arm(output, spec)
        attempts.extend(archives)
        valid = [row for row in rows[condition].values() if "execution_error" not in row]
        audits[condition] = {"planned": PAIRS, "batches": archives,
                             "states": dict(Counter(entry["state"] for entry in archives)),
                             "format_correct": sum(row["score"]["checks"]["format"] for row in valid),
                             "verdict_correct": sum(row["score"]["checks"]["verdict"] for row in valid),
                             "cost_and_usage": cost_record(MODEL, archives)}
    by_id_a, by_id_b = ({case["id"]: case for case in arms[arm]} for arm in ("a", "b"))
    groups = defaultdict(list)
    for source in freeze["pair_provenance"]:
        name = source["contrast"]
        if name == "label-preserving":
            name += "-" + by_id_a[source["case_id"]]["gold"]["verdict"]
        groups[name].append(source)
    contrasts = {
        name: {"planned_pairs": len(group), **score_pairs(group, rows["full-a"], rows["full-b"],
                                                          rows["question-only"], by_id_a, by_id_b)}
        for name, group in sorted(groups.items())
    }
    return {"arms": audits, "contrasts": contrasts, "all_attempt_cost_and_usage": cost_record(MODEL, attempts)}


def commands(proof, analysis, run):
    plans = {}
    for condition, sealed in proof.items():
        missing = [row["id"] for row in analysis["arms"][condition]["batches"] if row["state"] == "unsubmitted"]
        if not missing:
            continue
        output = run / MODEL / sealed["spec_version"]
        argv = [sys.executable, "-B", str(PROJECT / "scripts" / "run_ai_galaxy.py"),
                "--spec", sealed["spec_directory"], "--output", str(output), "--model", MODEL,
                "--max-tokens", str(CAP), "--reasoning-effort", EFFORT, "--batches", *missing]
        plans[condition] = {"batch_ids": missing, "argv": argv, "cwd": str(PROJECT),
                            "shell": "cd " + shlex.quote(str(PROJECT)) + " && " + shlex.join(argv)}
    return plans


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="All actions are local. The commands action prints plans.")
    parser.add_argument("action", choices=("publish", "verify", "commands", "replay"))
    parser.add_argument("--exchange", type=Path, default=EXCHANGE)
    parser.add_argument("--freeze", choices=("v1", "v2"), default="v1",
                        help="v1 uses the original completed GPT matrix; v2 uses the new 16-pair Sol 6.2 study")
    parser.add_argument("--require-sol62-match", action="store_true",
                        help="require all 48 Sol 6.2 v2 prompts and completed GPT archive replay")
    args = parser.parse_args()
    study = V1 if args.freeze == "v1" else V2
    if args.require_sol62_match and study == V1:
        parser.error("--require-sol62-match applies to --freeze v2; v1 already requires its complete GPT archive")
    try:
        freeze, arms, specs = checked_inputs(study, require_sol62_match=args.require_sol62_match)
        proof = transfer(args.exchange.resolve(), study.output, specs, publish=args.action == "publish")
        report = {
            "source_freeze_sha256": study.freeze_sha, "source_gpt_runtime_sha256": study.runtime_sha,
            "provider": {"endpoint": URL, "requested_model": MODEL, "reasoning_effort_requested": EFFORT,
                         "reasoning_effort_effective": None, "stream_requested": False, "max_tokens_requested": CAP},
            "response_shape": SHAPE, "planned_pairs": PAIRS, "planned_requests": 3 * PAIRS, "input_proof": proof,
            "run": str(study.output / MODEL),
            "interpretation": {
                "metadata_only": "Questions, observed values, ordered evidence IDs and source links are fixed in each "
                                 "pair. One reviewed digit-free methodology excerpt changes.",
                "original_gpt_comparability": "The prompts and verdict scorer match the original singleton GPT protocol. "
                                             "Provider route, effort and effective settings differ or are undisclosed.",
                "question_projection": "The single identical question-only projection serves both display arms.",
                "attempts": "One call per singleton and arm. The replay uses the original archived provider bytes, "
                            "keeps malformed or failed attempts and admits no substitute response.",
            },
        }
        if study == V2:
            verified = sum(condition["matched_historical_gpt_prompt_copies"] for condition in proof.values())
            report["gpt_reference"] = {
                "model": SOL62_MODEL, "planned_prompts": 3 * PAIRS, "actual_prompts_verified": verified,
                "all_conditions_replayed": all(condition["sol62_archive_verification"]["state"] == "complete_verified"
                                               for condition in proof.values()),
            }
            report["interpretation"]["original_gpt_comparability"] = (
                "All singleton prompts match the v2 source freeze. The GPT reference records actual Sol 6.2 "
                "archive coverage separately. Provider route and effective reasoning settings may differ."
            )
        if args.action == "replay":
            report["analysis"] = replay(freeze, arms, specs, study.output)
        elif args.action == "commands":
            report["launch_plans"] = commands(proof, replay(freeze, arms, specs, study.output), study.output)
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
