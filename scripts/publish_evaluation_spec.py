"""Publish a checksummed model-input-only evaluation pack for an independent runner."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import shutil
import sys
import tempfile


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from comparison_bench.dataset import load_cases, prompt_for_batch
from report_validation_repetition import opaque_prompt


VERSION = "scb-120-v1.0.0-opaque-direct"
HANDOFF = """# Claude Code evaluation handoff

Read manifest.json first. Run the same 20 direct-response batches once with one
Sonnet and once with one Opus available to the existing authorized Claude Code
session. Record the resolved model IDs for the two runs. Use the sibling
`claude-work/` as the execution workspace. Each model call should start a fresh
session with an empty tool allowlist and the exact UTF-8 contents of the listed
prompt as its user message. The packet itself specifies the task and answer
schema. Keep session, environment, and system instructions as consistent as the
interface permits. Use the least reasoning setting that is comparable to low
and enough response capacity for six examples. Record actual settings and any
unavailable knobs. Do not send the answer key, other batches, or earlier replies
to the model.

## Outputs

Write to the exchange root under
`deliveries/<spec_version>/<model_id>/<run_id>/`, using a unique run ID. Archive
each request, its exact raw assistant answer text when available, and the raw
provider execution record. Remove credentials from the raw execution record.
Record tool invocations, transport failures, and retries. A malformed assistant
response is an outcome. Retry only infrastructure failures with the same prompt
and preserve all attempts. Never supersede an already returned reply.

Write COMPLETE.json atomically last. It is one JSON object with the following
keys.

- `spec_version` and the SHA-256 of the exact manifest bytes as `manifest_sha256`.
- `model_id`, matching its directory, and `run_id`, matching its directory.
- `interface`, naming the actual Claude Code transport and version.
- `provider_settings` with requested_model, resolved_model, reasoning_effort,
  max_output_tokens, system_instructions, and a settings_limitations array.
  Use null for a setting the interface does not disclose, and explain in the
  limitations. Include additional settings or version metadata where available.
- `tool_policy` set to "disabled". Record restrictions and any deviation from
  comparable settings in provider_settings and every observed tool call below.
- `attempts`, one record for each attempted batch. Each entry has `batch_id`,
  one-indexed integer `attempt`, `status` ("ok" or "transport_error"),
  `request_path`, `request_sha256`, `response_path`, `response_sha256`,
  `provider_record_path`, `provider_record_sha256`, `error`, and `tool_calls`
  (an array). Use relative file paths inside the run directory. The request
  bytes must match the corresponding prompt file. Write the raw reply as plain
  UTF-8. For transport errors with no reply, set the two reply fields to null.
  Preserve the provider record for every attempt. A successful attempt has
  null error. Mark unknown settings explicitly and leave partial deliveries
  open until no more work will be written to them.

This handoff contains model-visible inputs and run metadata. Gold labels, source
case identifiers, references used for evaluation, and scoring stay with Codex.
"""


def digest(data):
    return sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode()


def write_fixed(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Published artifact differs from the requested freeze: {path}.")
        return
    with path.open("xb") as stream:
        stream.write(content)


def publish(study, exchange):
    raw_freeze = (study / "freeze.json").read_bytes()
    freeze = json.loads(raw_freeze)
    sources = freeze["data_sha256"]
    files = [study / "frozen-code" / path for path in sources]
    for file, expected in zip(files, sources.values()):
        if digest(file.read_bytes()) != expected:
            raise ValueError(f"Frozen validation data differs: {file}.")
    cases = load_cases(files)
    random.Random(freeze["seed"]).shuffle(cases)
    config = json.loads((study / "luna-direct/config.json").read_bytes())
    size = freeze["batch_size"]
    if [case["id"] for case in cases] != config["case_ids"] or len(cases) != freeze["case_count"]:
        raise ValueError("Reconstructed sequence differs from the formal GPT comparison.")
    batches, mapping, prompts = [], [], {}
    for index, offset in enumerate(range(0, len(cases), size), start=1):
        chunk = cases[offset:offset + size]
        ids = [case["id"] for case in chunk]
        visible = [f"q{i:02d}" for i in range(1, len(chunk) + 1)]
        batch_id = f"{index:03d}"
        named_path = study / "luna-direct" / f"call-{batch_id}.json"
        original = json.loads(named_path.read_bytes())["prompt"]
        prompt = prompt_for_batch(chunk, "full", "direct", opaque_case_ids=True)
        if prompt != opaque_prompt(original, ids):
            raise ValueError(f"Batch {batch_id} changes more than the display keys.")
        path = f"batches/{batch_id}.prompt.txt"
        content = prompt.encode("utf-8")
        prompts[path] = content
        batches.append({
            "batch_id": batch_id, "prompt_path": path, "prompt_sha256": digest(content),
            "case_positions": list(range(offset + 1, offset + len(chunk) + 1)),
            "visible_case_ids": visible,
        })
        mapping.append({"batch_id": batch_id, "case_ids": ids, "visible_case_ids": visible})
    manifest = encode({
        "spec_version": VERSION, "view": "full", "numeric_mode": "direct",
        "model_visible_case_id_rule": "Position IDs q01 through q06 reset within each batch.",
        "official_freeze_hash": digest(raw_freeze),
        "expected_cases": len(cases), "expected_batches": len(batches),
        "cohorts": {"authored": 90, "wdi": 30},
        "model_settings": {
            "batch_size": size, "case_order_seed": freeze["seed"],
            "reasoning_effort_requested": freeze["reasoning_effort"],
            "timeout_seconds": config["timeout_seconds"], "tools": [],
            "retries_policy": "Retain first returned reply. Retry transport failures only.",
        },
        "batches": batches,
    })
    shared = {"HANDOFF.md": HANDOFF.encode(), "manifest.json": manifest, **prompts}
    private = study / "exchange-mappings" / f"{VERSION}.json"
    private.parent.mkdir(parents=True, exist_ok=True)
    write_fixed(private, encode({
        "spec_version": VERSION, "manifest_sha256": digest(manifest),
        "source_hashes": sources, "official_freeze_hash": digest(raw_freeze),
        "seed": freeze["seed"], "batch_size": size,
        "reasoning_effort": freeze["reasoning_effort"], "batches": mapping,
    }))
    spec = exchange / "spec" / VERSION
    spec.parent.mkdir(parents=True, exist_ok=True)
    (exchange / "claude-work").mkdir(exist_ok=True)
    (exchange / "deliveries" / VERSION).mkdir(parents=True, exist_ok=True)
    if spec.exists():
        for path, content in shared.items():
            if (spec / path).read_bytes() != content:
                raise ValueError(f"Published spec differs: {spec / path}. Use a new version.")
    else:
        staging = Path(tempfile.mkdtemp(prefix=f".{VERSION}-", dir=spec.parent))
        try:
            (staging / "batches").mkdir()
            for path, content in shared.items():
                (staging / path).write_bytes(content)
            staging.rename(spec)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    return {"spec_directory": str(spec), "manifest_sha256": digest(manifest),
            "cases": len(cases), "batches": len(batches)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("exchange", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(publish(args.study.resolve(), args.exchange.resolve()), indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
