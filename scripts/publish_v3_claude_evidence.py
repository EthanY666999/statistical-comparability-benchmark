"""Publish the frozen V3 mixed evidence intervention inputs for Claude Desktop."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile

from publish_evaluation_spec import PROJECT, digest, encode, write_fixed
from publish_v3_evaluation_spec import HANDOFF

from comparison_bench.dataset import case_keys, load_cases, prompt_for_batch


STUDY = PROJECT / "runs" / "comparison-v3-evidence-mixed-v2"
EXCHANGE = PROJECT.with_name(PROJECT.name + "-claude-exchange")
FREEZE_VERSION = "scb-v3-evidence-mixed-v2"
FREEZE_SHA256 = "11e096929c29a9bd9cc5f732ec2bab78398728078a98c3d673e7ef8c3362fbcf"
CONDITIONS = {
    "full-a": ("a", "full"),
    "full-b": ("b", "full"),
    "question-only": ("a", "question-only"),
}


def runner_settings(runtime, name, view, source, size):
    expected = {
        "--numeric-mode": "direct",
        "--batch-size": str(size),
        "--view": view,
        "--data": source,
    }
    settings = set()
    for key, record in runtime["conditions"].items():
        if key.partition("-")[2] != name:
            continue
        args = record["runner_arguments"]
        values = dict(zip(args, args[1:]))
        if (record["batches"] != 4 or "--opaque-case-ids" not in args or "--verdict-only" not in args
                or "--seed" in args or any(values.get(flag) != value for flag, value in expected.items())):
            raise ValueError(f"Unexpected settings in the frozen runtime condition {key}.")
        settings.add((values["--effort"], int(values["--timeout"])))
    if len(settings) != 1:
        raise ValueError(f"No common frozen effort and timeout for {name}.")
    effort, timeout = settings.pop()
    if not effort or timeout <= 0:
        raise ValueError(f"Invalid frozen effort or timeout for {name}.")
    return effort, timeout


def render(cases, view, size):
    prompts, public_batches, private_batches = {}, [], []
    for offset in range(0, len(cases), size):
        chunk = cases[offset:offset + size]
        if len({case["family"] for case in chunk}) != size:
            raise ValueError("Intervention batch repeats a source product or is incomplete.")
        batch_id = f"{offset // size + 1:03d}"
        path = f"batches/{batch_id}.prompt.txt"
        content = prompt_for_batch(chunk, view, "direct", opaque_case_ids=True, verdict_only=True).encode("utf-8")
        keys = case_keys(chunk, opaque=True)
        prompts[path] = content
        public_batches.append({
            "batch_id": batch_id, "prompt_path": path, "prompt_sha256": digest(content),
            "case_positions": list(range(offset + 1, offset + size + 1)), "visible_case_ids": list(keys),
        })
        private_batches.append({"batch_id": batch_id, "case_ids": list(keys.values()), "visible_case_ids": list(keys)})
    return prompts, public_batches, private_batches


def write_spec(spec, files):
    if spec.exists():
        inventory = {path.relative_to(spec).as_posix() for path in spec.rglob("*") if path.is_file()}
        if inventory != set(files) or any((spec / path).read_bytes() != data for path, data in files.items()):
            raise ValueError(f"Published specification differs: {spec}.")
        return
    staging = Path(tempfile.mkdtemp(prefix=f".{spec.name}-", dir=spec.parent))
    try:
        (staging / "batches").mkdir()
        for path, content in files.items():
            (staging / path).write_bytes(content)
        staging.rename(spec)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def publish(exchange):
    freeze_bytes = (STUDY / "freeze.json").read_bytes()
    runtime_bytes = (STUDY / "runtime-protocol.json").read_bytes()
    freeze, runtime = json.loads(freeze_bytes), json.loads(runtime_bytes)
    original_hash = digest(freeze_bytes)
    size, count, seed = freeze["batch_size"], freeze["pair_count"], freeze["runner_seed"]
    if (original_hash != FREEZE_SHA256 or original_hash != runtime["freeze_sha256"]
            or freeze["version"] != FREEZE_VERSION or (size, count, seed) != (6, 24, None)):
        raise ValueError("The mixed intervention freeze differs from the registered study.")
    runner_hashes = runtime["runner_sha256"]
    for path, expected in runner_hashes.items():
        if digest((PROJECT / path).read_bytes()) != expected:
            raise ValueError(f"Runtime source differs from the frozen runner: {path}.")

    sources, arms, rendered = {}, {}, {}
    for arm in ("a", "b"):
        path = STUDY / f"arm-{arm}.jsonl"
        source = path.relative_to(PROJECT).as_posix()
        expected = freeze["file_sha256"][arm]
        if digest(path.read_bytes()) != expected:
            raise ValueError(f"Frozen intervention arm differs: {path}.")
        sources[arm] = {source: expected}
        arms[arm] = load_cases([path])
        if len(arms[arm]) != count:
            raise ValueError(f"Frozen arm {arm} has an unexpected number of cases.")
        for view in ("full", "question-only"):
            prompts, batches, mapping = render(arms[arm], view, size)
            if [batch["prompt_sha256"] for batch in batches] != freeze["prompt_sha256"][arm][view]:
                raise ValueError(f"Rendered {arm} {view} prompts differ from the frozen fingerprints.")
            rendered[arm, view] = prompts, batches, mapping

    provenance = freeze["pair_provenance"]
    if len(provenance) != count:
        raise ValueError("Frozen provenance count differs from the paired arms.")
    for a, b, pair in zip(arms["a"], arms["b"], provenance):
        if (a["id"] != b["id"] or a["id"] != pair["case_id"] or a["question"] != b["question"]
                or a["family"] != b["family"]):
            raise ValueError("Intervention arm IDs, families or proposed analyses differ.")
    if rendered["a", "question-only"][0] != rendered["b", "question-only"][0]:
        raise ValueError("Question-only prompts differ between intervention arms.")

    specifications = []
    for name, (arm, view) in CONDITIONS.items():
        source = next(iter(sources[arm]))
        effort, timeout = runner_settings(runtime, name, view, source, size)
        version = f"{FREEZE_VERSION}-{name}-{count}-opaque-direct"
        prompts, batches, mapping = rendered[arm, view]
        overlay = STUDY / "claude-studies" / name
        overlay_bytes = encode({
            "version": version, "source_freeze_sha256": original_hash,
            "source_runtime_protocol_sha256": digest(runtime_bytes), "files": sources[arm],
            "runner_sha256": runner_hashes,
            "prompt_sha256": {"joint-full": [batch["prompt_sha256"] for batch in batches]},
            "count": count, "effort": effort, "seed": seed, "view": view,
            "batch_size": size, "timeout_seconds": timeout, "verdict_only": True,
        })
        overlay_hash = digest(overlay_bytes)
        manifest = encode({
            "spec_version": version, "view": view, "numeric_mode": "direct", "evaluation_target": "verdict-only",
            "model_visible_case_id_rule": f"Position IDs q01 through q{size:02d} reset within each batch.",
            "official_freeze_hash": overlay_hash, "expected_cases": count, "expected_batches": len(batches),
            "cohorts": {"authored": count, "wdi": 0},
            "model_settings": {
                "batch_size": size, "case_order_seed": seed, "reasoning_effort_requested": effort,
                "timeout_seconds": timeout, "tools": [],
                "retries_policy": "Retain first returned reply. Retry transport failures only.",
            },
            "batches": batches,
        })
        manifest_hash = digest(manifest)
        private = overlay / "exchange-mappings" / f"{version}.json"
        private.parent.mkdir(parents=True, exist_ok=True)
        write_fixed(overlay / "freeze.json", overlay_bytes)
        write_fixed(private, encode({
            "spec_version": version, "manifest_sha256": manifest_hash, "source_hashes": sources[arm],
            "official_freeze_hash": overlay_hash, "seed": seed, "batch_size": size,
            "reasoning_effort": effort, "batches": mapping,
        }))
        spec = exchange / "spec" / version
        spec.parent.mkdir(parents=True, exist_ok=True)
        write_spec(spec, {"HANDOFF.md": HANDOFF.encode("utf-8"), "manifest.json": manifest, **prompts})
        specifications.append({
            "spec_version": version, "spec_directory": str(spec), "manifest_sha256": manifest_hash,
            "study_directory": str(overlay), "private_mapping": str(private), "overlay_sha256": overlay_hash,
            "view": view, "cases": count, "batches": [batch["batch_id"] for batch in batches],
        })
    return specifications


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exchange", nargs="?", type=Path, default=EXCHANGE)
    args = parser.parse_args()
    try:
        print(json.dumps(publish(args.exchange.resolve()), indent=2, ensure_ascii=False))
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
