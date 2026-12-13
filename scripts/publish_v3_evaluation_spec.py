"""Publish the verified V3 joint-full prompts for a command-driven evaluator."""

import argparse
import json
from pathlib import Path
import random
import shutil
import tempfile

from publish_evaluation_spec import PROJECT, digest, encode, write_fixed

from comparison_bench.dataset import load_cases, prompt_for_batch


COHORTS = {
    "neutral": ("neutral-rewrite-freeze.json", None, 90),
    "fresh": ("freeze.json", None, 36),
    "challenge": ("freeze.json", "scb-v3-challenge-v1", 36),
    "scale-wave1": ("freeze.json", "scb-v3-scale-wave1-v1", 72),
    "scale-wave2": ("freeze.json", "scb-v3-scale-wave2-v1", 66),
    "scale-wave3": ("freeze.json", "scb-v3-scale-wave3-v1", 100),
}
ARCHIVE_MODELS = {"luna": "gpt-6-luna", "sol61": "gpt-6.1-sol", "sol62": "gpt-6.2-sol"}
HANDOFF = """# Claude evaluation handoff

This specification contains model inputs and delivery metadata. Start work only
on receipt of a new command from the experiment coordinator. Follow the model,
route, view, reasoning setting and batch IDs authorized in that command. Read
the listed prompt as exact UTF-8 and preserve the bytes as the request archive.
Use fresh model contexts, one authorized batch per request. If the command uses
the direct route, use the empty tool allowlist and send the prompt as the exact
user message. If the command specifies a subagent, preserve the wrapper and
actual tool policy and report the route as subagent. Keep other batches,
previous replies, answers and scoring out of model context.

## Delivery

Use the exchange's command and status convention in `control/README.md`. Write
under `deliveries/<spec_version>/<model_id>/<run_id>/`. Preserve each attempt's
request bytes, exact raw reply if available, and raw provider execution record.
Record transport failures and retry only those failures using identical input.
Keep the first returned reply, including when it fails to parse. Keep secrets
out of delivery artifacts. Report actual settings and tool calls.

Write `COMPLETE.json` atomically after archiving the authorized attempts. Include
`command_id`, `spec_version`, `manifest_sha256` from the exact manifest bytes,
`model_id`, `run_id`, `interface`, `provider_settings`, `tool_policy`, and
`attempts`. Use the actual requested and resolved model IDs, reasoning effort,
max output tokens, and system instructions in provider settings. Use null for
an undisclosed setting and explain it in `settings_limitations`. Every attempt
includes `batch_id`, one-based `attempt`, `status` (ok or transport_error),
`request_path`, `request_sha256`, `response_path`, `response_sha256`,
`provider_record_path`, `provider_record_sha256`, `error`, and `tool_calls`.
Paths are relative to the delivery directory. A failure without a reply uses
null response fields. Record the applicable wrapper or alternate transport
metadata and report any unavailable raw provider evidence explicitly. Post
the command status and return to standby.
"""


def publish(cohort, exchange):
    freeze_name, freeze_version, expected_count = COHORTS[cohort]
    version = f"scb-v3-{cohort}-{expected_count}-opaque-direct"
    study = PROJECT / "runs" / f"comparison-v3-{cohort}"
    freeze_bytes = (study / freeze_name).read_bytes()
    freeze = json.loads(freeze_bytes)
    if freeze.get("version") != freeze_version:
        raise ValueError(f"Unexpected freeze version for {cohort}.")

    sources = freeze["files"]
    files = [PROJECT / path for path in sources]
    for path, expected in zip(files, sources.values()):
        if digest(path.read_bytes()) != expected:
            raise ValueError(f"Frozen data differs: {path}.")
    cases = load_cases(files)
    seed, size = freeze["seed"], freeze["batch_size"]
    if seed is not None:
        random.Random(seed).shuffle(cases)
    case_ids = [case["id"] for case in cases]
    freeze_count = freeze.get("count", freeze.get("evaluated_cases"))
    if len(cases) != freeze_count or freeze_count != expected_count:
        raise ValueError("Frozen case count differs.")
    if "case_ids_in_prompt_order" in freeze and case_ids != freeze["case_ids_in_prompt_order"]:
        raise ValueError("Frozen case order or count differs.")

    archives, timeouts = [], set()
    expected_config = {
        "case_ids": case_ids, "source_hashes": sources, "seed": seed, "batch_size": size,
        "view": "full", "numeric_mode": "direct", "effort": freeze["effort"],
        "prompt_protocol": "measurements-v4-opaque-ids", "backend": "codex",
    }
    for alias, model in ARCHIVE_MODELS.items():
        directory = study / f"{alias}-joint-full"
        config_path = directory / "config.json"
        if not config_path.is_file():
            continue
        config = json.loads(config_path.read_bytes())
        if config.get("model") != model or any(config.get(k) != v for k, v in expected_config.items()):
            raise ValueError(f"Archived condition differs from the frozen joint-full protocol: {directory}.")
        archives.append(directory)
        timeouts.add(config.get("timeout_seconds"))
    timeout = freeze.get("timeout_seconds")
    if timeout is None and len(timeouts) == 1:
        timeout = next(iter(timeouts))
    if type(timeout) is not int or timeout <= 0 or timeouts - {timeout}:
        raise ValueError("A common positive timeout must be verified from the freeze or matching GPT runs.")

    frozen_prompts = freeze.get("prompt_sha256", {}).get("joint-full")
    if frozen_prompts is None and cohort != "neutral":
        raise ValueError("The freeze is missing the joint-full prompt fingerprints.")
    archived_batch_count = 0

    batches, private_batches, prompts, prompt_hashes = [], [], {}, []
    for offset in range(0, len(cases), size):
        chunk = cases[offset:offset + size]
        batch_id = f"{offset // size + 1:03d}"
        ids = [case["id"] for case in chunk]
        visible = [f"q{position:02d}" for position in range(1, len(ids) + 1)]
        prompt = prompt_for_batch(chunk, "full", "direct", opaque_case_ids=True)
        copies = 0
        for archive in archives:
            call = archive / f"call-{batch_id}.json"
            if not call.is_file():
                continue
            retained = json.loads(call.read_bytes())
            if retained["prompt"] != prompt or retained["cases"] != ids:
                raise ValueError(f"Archived request disagrees with reconstructed batch: {call}.")
            copies += 1
        if frozen_prompts is None and copies < 2:
            raise ValueError(f"Without prompt fingerprints, batch {batch_id} needs two identical archived requests.")
        archived_batch_count += bool(copies)
        content = prompt.encode("utf-8")
        prompt_path = f"batches/{batch_id}.prompt.txt"
        prompt_hash = digest(content)
        prompt_hashes.append(prompt_hash)
        prompts[prompt_path] = content
        batches.append({
            "batch_id": batch_id, "prompt_path": prompt_path, "prompt_sha256": prompt_hash,
            "case_positions": list(range(offset + 1, offset + len(ids) + 1)), "visible_case_ids": visible,
        })
        private_batches.append({"batch_id": batch_id, "case_ids": ids, "visible_case_ids": visible})
    if frozen_prompts is not None and prompt_hashes != frozen_prompts:
        raise ValueError("Rendered V3 requests do not match the frozen joint-full fingerprint list.")

    official_freeze_hash = digest(freeze_bytes)
    manifest = encode({
        "spec_version": version, "view": "full", "numeric_mode": "direct",
        "model_visible_case_id_rule": f"Position IDs q01 through q{size:02d} reset within each batch.",
        "official_freeze_hash": official_freeze_hash, "expected_cases": len(cases), "expected_batches": len(batches),
        "cohorts": {"authored": len(cases), "wdi": 0},
        "model_settings": {
            "batch_size": size, "case_order_seed": seed, "reasoning_effort_requested": freeze["effort"],
            "timeout_seconds": timeout, "tools": [],
            "retries_policy": "Retain first returned reply. Retry transport failures only.",
        },
        "batches": batches,
    })
    manifest_hash = digest(manifest)
    private = study / "exchange-mappings" / f"{version}.json"
    private.parent.mkdir(exist_ok=True)
    write_fixed(private, encode({
        "spec_version": version, "manifest_sha256": manifest_hash, "source_hashes": sources,
        "official_freeze_hash": official_freeze_hash, "seed": seed, "batch_size": size,
        "reasoning_effort": freeze["effort"], "batches": private_batches,
    }))

    shared = {"HANDOFF.md": HANDOFF.encode("utf-8"), "manifest.json": manifest, **prompts}
    spec = exchange / "spec" / version
    if spec.exists():
        inventory = {p.relative_to(spec).as_posix() for p in spec.rglob("*") if p.is_file()}
        if inventory != set(shared) or any((spec / p).read_bytes() != content for p, content in shared.items()):
            raise ValueError(f"Published specification differs: {spec}.")
    else:
        staging = Path(tempfile.mkdtemp(prefix=f".{version}-", dir=spec.parent))
        try:
            (staging / "batches").mkdir()
            for p, content in shared.items():
                (staging / p).write_bytes(content)
            staging.rename(spec)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    return {"spec_version": version, "spec_directory": str(spec), "manifest_sha256": manifest_hash,
            "private_mapping": str(private), "cases": len(cases), "batches": len(batches),
            "frozen_prompt_fingerprints": frozen_prompts is not None,
            "batches_verified_against_gpt_archive": archived_batch_count,
            "last_batch_visible_ids": batches[-1]["visible_case_ids"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=COHORTS)
    parser.add_argument("exchange", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(publish(args.cohort, args.exchange.resolve()), indent=2, ensure_ascii=False))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
