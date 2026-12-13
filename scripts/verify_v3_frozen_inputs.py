"""Verify and optionally restore the six published V3 direct input specifications offline."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import random
import sys
from tempfile import NamedTemporaryFile

sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from comparison_bench.dataset import load_cases, prompt_for_batch
from publish_v3_evaluation_spec import COHORTS, HANDOFF, encode


BUNDLE = PROJECT / "comparison_bench/data/neutral_v3/frozen_specs"
INDEX_SHA256 = "607f1afc1252cb7de2110dd819b17794da5d9c70f42df2ddda0b53612f8d1f6e"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    require(digest(data) == expected, f"SHA-256 differs for {path}.")
    return data


def frozen_path(relative):
    path = PurePosixPath(relative)
    require(not path.is_absolute() and bool(path.parts) and ".." not in path.parts,
            f"Expected a portable relative path: {relative!r}.")
    return Path(*path.parts)


def frozen_cases(freeze, project, study_files):
    for name, expected in freeze.get("runner_sha256", {}).items():
        checked(project / frozen_path(name), expected)
    sources = freeze["files"]
    candidates = freeze.get("candidate_file_sha256")
    for name, expected in (candidates or sources).items():
        checked(project / frozen_path(name), expected)
    cases = load_cases([project / frozen_path(name) for name in (candidates or sources)])
    if candidates is not None:
        order = freeze["case_ids_in_prompt_order"]
        by_id = {case["id"]: case for case in cases}
        require(len(order) == len(cases) == len(by_id) and len(order) == len(set(order))
                and set(by_id) == set(order), "Ordered cohort and exact authored candidates differ.")
        cases = [by_id[case_id] for case_id in order]
        require(len(sources) == 1, "A reconstructed cohort must have exactly one frozen evaluation-order file.")
        (relative, expected), = sources.items()
        output = frozen_path(relative)
        require(output in study_files, f"Unexpected evaluation-order path: {relative}.")
        content = "".join(
            json.dumps(case, ensure_ascii=False, separators=(",", ":")) + "\n" for case in cases
        ).encode("utf-8")
        require(digest(content) == expected, f"Reconstructed bytes differ for {relative}.")
        study_files[output] = content
    elif freeze["seed"] is not None:
        random.Random(freeze["seed"]).shuffle(cases)
    if "case_ids_in_prompt_order" in freeze:
        require([case["id"] for case in cases] == freeze["case_ids_in_prompt_order"],
                "Visible batch order does not match the base freeze.")
    return cases


def verify(bundle=BUNDLE, project=PROJECT):
    index = json.loads(checked(bundle / "index.json", INDEX_SHA256))
    require(index["schema_version"] == 1 and list(index["cohorts"]) == list(COHORTS),
            "Unexpected frozen input index.")
    for name, expected in index["input_renderer_sha256"].items():
        checked(project / frozen_path(name), expected)
    handoff = HANDOFF.encode("utf-8")
    require(digest(handoff) == index["shared_handoff_sha256"], "The generated handoff differs from the archived bytes.")
    study_files, public_files, verified, seen_ids = {}, {}, {}, set()
    for cohort, pin in index["cohorts"].items():
        freeze_name, freeze_version, n = COHORTS[cohort]
        require(pin["freeze_file"] == freeze_name and pin["cases"] == n, f"{cohort}: wrong frozen identity.")
        study = Path("runs") / f"comparison-v3-{cohort}"
        if cohort.startswith("scale-wave"):
            study_files[study / "evaluation-order.jsonl"] = None
        freeze_bytes = checked(bundle / cohort / freeze_name, pin["freeze_sha256"])
        manifest_bytes = checked(bundle / cohort / "manifest.json", pin["public_manifest_sha256"])
        freeze, manifest = json.loads(freeze_bytes), json.loads(manifest_bytes)
        require(freeze.get("version") == freeze_version
                and manifest["spec_version"] == pin["spec_version"]
                and manifest["official_freeze_hash"] == pin["freeze_sha256"]
                and manifest["numeric_mode"] == "direct" and manifest["view"] == "full"
                and manifest["expected_cases"] == n and manifest["expected_batches"] == pin["batches"]
                and manifest["cohorts"] == {"authored": n, "wdi": 0},
                f"{cohort}: public specification differs from the base freeze.")
        study_files[study / freeze_name] = freeze_bytes
        cases = frozen_cases(freeze, project, study_files)
        ids = {case["id"] for case in cases}
        require(len(cases) == len(ids) == n == freeze.get("count", freeze.get("evaluated_cases"))
                and not ids & seen_ids, f"{cohort}: missing, duplicated or shared cases.")
        seen_ids.update(ids)
        settings = manifest["model_settings"]
        size, timeout = freeze["batch_size"], settings["timeout_seconds"]
        require(type(size) is int and size > 0 and settings["batch_size"] == size
                and settings["case_order_seed"] == freeze["seed"]
                and settings["reasoning_effort_requested"] == freeze["effort"]
                and settings["tools"] == [] and type(timeout) is int and timeout > 0
                and freeze.get("timeout_seconds", timeout) == timeout,
                f"{cohort}: direct arm settings differ.")
        chunks = [cases[offset:offset + size] for offset in range(0, n, size)]
        require(len(chunks) == len(manifest["batches"]) == pin["batches"],
                f"{cohort}: direct batch inventory differs.")
        prompt_hashes = freeze.get("prompt_sha256", {})
        if "matched_verdict_freeze_sha256" in pin:
            name = "matched-verdict-freeze.json"
            raw = checked(bundle / cohort / name, pin["matched_verdict_freeze_sha256"])
            companion = json.loads(raw)
            require(companion["base_freeze_sha256"] == pin["freeze_sha256"]
                    and companion["protocol"] == "measurements-v4-opaque-ids-matched-verdict-v3",
                    f"{cohort}: matched verdict freeze differs.")
            study_files[study / name] = raw
            prompt_hashes = {**prompt_hashes, **{f"verdict-{view}": values
                                              for view, values in companion["prompt_sha256"].items()}}
        for mode in ("verdict-full", "verdict-question-only"):
            require(len(prompt_hashes[mode]) == len(chunks), f"{cohort}: incomplete {mode} freeze.")

        spec = Path("spec") / pin["spec_version"]
        public_files[spec / "manifest.json"] = manifest_bytes
        public_files[spec / "HANDOFF.md"] = handoff
        private_batches, direct_hashes = [], []
        for i, (group, original) in enumerate(zip(chunks, manifest["batches"])):
            batch_id = f"{i + 1:03d}"
            path = f"batches/{batch_id}.prompt.txt"
            visible = [f"q{j + 1:02d}" for j in range(len(group))]
            direct = prompt_for_batch(group, "full", "direct", opaque_case_ids=True).encode("utf-8")
            direct_hashes.append(digest(direct))
            expected = {
                "batch_id": batch_id, "prompt_path": path, "prompt_sha256": direct_hashes[-1],
                "case_positions": list(range(i * size + 1, i * size + len(group) + 1)),
                "visible_case_ids": visible,
            }
            require(original == expected, f"{cohort}/{batch_id}: reconstructed direct input differs.")
            public_files[spec / path] = direct
            private_batches.append({"batch_id": batch_id, "case_ids": [case["id"] for case in group],
                                    "visible_case_ids": visible})
            for view in ("full", "question-only"):
                verdict = prompt_for_batch(group, view, "direct", opaque_case_ids=True, verdict_only=True)
                require(digest(verdict.encode("utf-8")) == prompt_hashes[f"verdict-{view}"][i],
                        f"{cohort}/{batch_id}: reconstructed verdict-{view} input differs.")
        require(prompt_hashes.get("joint-full", direct_hashes) == direct_hashes,
                f"{cohort}: direct prompts differ from the base freeze.")
        mapping = encode({
            "spec_version": pin["spec_version"], "manifest_sha256": pin["public_manifest_sha256"],
            "source_hashes": freeze["files"], "official_freeze_hash": pin["freeze_sha256"],
            "seed": freeze["seed"], "batch_size": size, "reasoning_effort": freeze["effort"],
            "batches": private_batches,
        })
        require(digest(mapping) == pin["private_mapping_sha256"], f"{cohort}: private mapping bytes differ.")
        study_files[study / "exchange-mappings" / f"{pin['spec_version']}.json"] = mapping
        verified[cohort] = {
            "cases": n, "direct_batches": len(chunks), "last_prompt_visible_ids": private_batches[-1]["visible_case_ids"],
            "freeze_sha256": pin["freeze_sha256"], "manifest_sha256": pin["public_manifest_sha256"],
            "private_mapping_sha256": pin["private_mapping_sha256"], "verified_verdict_prompts": 2 * len(chunks),
        }
    require(len(seen_ids) == index["total_cases"] == 400
            and sum(entry["direct_batches"] for entry in verified.values()) == index["direct_batches"] == 67,
            "The verified six-cohort totals differ from the pinned index.")
    require(all(data is not None for data in study_files.values()), "Missing reconstructed evaluation-order data.")
    return verified, study_files, public_files


def audit_destination(root, relative, content):
    path = root
    for part in relative.parts:
        path /= part
        require(not path.is_symlink(), f"Refusing to restore through a symbolic link: {path}.")
        if path != root / relative and path.exists():
            require(path.is_dir(), f"Expected a directory: {path}.")
    if path.exists():
        require(path.is_file() and path.read_bytes() == content, f"Existing bytes differ: {path}.")
    return path


def restore(plans):
    destinations = {}
    for root, artifacts in plans:
        for component in (root, *root.parents):
            require(not component.exists() or component.is_dir(), f"Expected a directory: {component}.")
        for relative, content in artifacts.items():
            path = audit_destination(root, relative, content)
            require(path not in destinations or destinations[path] == content,
                    f"Conflicting restoration entries: {path}.")
            destinations[path] = content
    written = 0
    for path, content in destinations.items():
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        # A temporary sibling plus an exclusive hard link publishes whole bytes without replacing any file.
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(content)
                stream.flush()
                try:
                    os.link(temporary, path)
                    written += 1
                except FileExistsError:
                    require(path.is_file() and not path.is_symlink() and path.read_bytes() == content,
                            f"Existing bytes differ: {path}.")
            finally:
                temporary.unlink()
    return {"already_present": len(destinations) - written, "written": written}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Default is verification only. Restoration excludes model replies and provider records. "
               "Replaying scores requires the separately archived GPT or gateway results, or the Claude "
               "delivery and import records, with their original request and reply provenance.",
    )
    parser.add_argument("--restore-study-inputs", type=Path, metavar="CHECKOUT",
                        help="Create missing freezes, reconstructed evaluation-order files and private batch "
                             "mappings under CHECKOUT/runs. No results are copied.")
    parser.add_argument("--exchange", type=Path, metavar="EXCHANGE",
                        help="Create missing public manifests, exact prompt text and handoffs under EXCHANGE/spec.")
    args = parser.parse_args(argv)
    try:
        verified, study_files, public_files = verify()
        plans = []
        if args.restore_study_inputs is not None:
            plans.append((args.restore_study_inputs.resolve(), study_files))
        if args.exchange is not None:
            plans.append((args.exchange.resolve(), public_files))
        result = {"cohorts": verified, "verified_cases": 400, "verified_direct_prompts": 67,
                  "verified_verdict_prompts": 134, "restored": restore(plans) if plans else None}
        print(encode(result).decode("utf-8"), end="")
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
