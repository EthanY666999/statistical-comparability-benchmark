"""Accept finished Claude Desktop deliveries and issue at most one direct evaluation round."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from dispatch_claude_round import FINAL, dispatch
from import_claude_delivery import import_delivery

COHORTS = (
    ("challenge", 36), ("fresh", 36), ("scale-wave1", 72),
    ("scale-wave2", 66), ("scale-wave3", 100), ("neutral", 90),
)
MODELS = {"sonnet": "claude-sonnet-5-5", "opus": "claude-opus-5-5"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pick(exchange, runs, take):
    study_by_version = {f"scb-v3-{key}-{count}-opaque-direct": runs / f"comparison-v3-{key}"
                        for key, count in COHORTS}
    control = exchange / "control"
    imported, covered, attempts = [], {}, {}
    waiting, blocked = [], []
    for path in sorted((control / "commands").glob("*.json")):
        command = load(path)
        spec, model = (command[key] for key in ("spec_version", "model_id"))
        if spec not in study_by_version or model not in MODELS.values():
            continue
        command_id = command["command_id"]
        marker = control / "status" / path.name
        if not marker.exists():
            waiting.append({"command_id": command_id, "stage": "command_written_no_worker_status",
                            "model": model, "version": spec, "batches": command["batch_ids"]})
            continue
        status = load(marker)
        if (status.get("command_id"), status.get("spec_version"), status.get("model_id")) != (
                command_id, spec, model):
            raise ValueError(f"The status for {command_id} does not match its command.")
        stage = str(status.get("status", status.get("state", ""))).lower()
        if stage not in FINAL:
            waiting.append({"command_id": command_id, "stage": stage})
            continue
        if stage in {"blocked", "quota_blocked"}:
            blocked.append({"command_id": command_id, "stage": stage, "key": (spec, model),
                            "batches": command["batch_ids"]})
        key = spec, model
        for batch_id in command["batch_ids"]:
            attempts[key, batch_id] = attempts.get((key, batch_id), 0) + 1
        delivered = status.get("delivery_path")
        if delivered is None:
            continue
        delivered = Path(delivered)
        run_id = delivered.name
        expected = exchange / "deliveries" / spec / model / run_id
        if delivered.resolve() != expected.resolve() or not (expected / "COMPLETE.json").is_file():
            waiting.append({"command_id": command_id, "stage": "awaiting completion marker"})
            continue
        study = study_by_version[spec]
        result = import_delivery(exchange, study, model, run_id, study / "claude-imports",
                                 command_id=command_id, version=spec)
        summary = load(Path(result["directory"]) / "summary.json")
        covered.setdefault(key, set()).update(summary["command_coverage"]["returned_batch_ids"])
        if result["imported"]:
            imported.append({"command": command_id, "scored": summary["evaluated"], "strict": summary["strict_correct"],
                             "parse_errors": summary["parse_errors"], "transport_errors": summary["execution_errors"]})
    if waiting:
        return {"waiting": waiting, "imported": imported}
    unresolved = [item for item in blocked if set(item["batches"]) - covered.get(item["key"], set())]
    if unresolved:
        return {"blocked": unresolved, "imported": imported}
    for spec in study_by_version:
        source = exchange / "spec" / spec / "manifest.json"
        if not source.is_file():
            continue
        for alias, model in MODELS.items():
            batch_ids = [row["batch_id"] for row in load(source)["batches"]
                         if row["batch_id"] not in covered.get((spec, model), set())]
            allowed = [batch_id for batch_id in batch_ids if attempts.get(((spec, model), batch_id), 0) < 2][:take]
            if not allowed:
                continue
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
            command_id = f"{alias}-{spec.removesuffix('-opaque-direct')}-{allowed[0]}-{allowed[-1]}-{stamp}"
            instruction = dispatch(exchange, command_id, spec, model, "full", allowed, "claude_code_desktop_subagent")
            return {"command_id": command_id, "model": model, "version": spec, "batches": allowed,
                    "desktop_instruction": instruction, "imported": imported}
    return {"available_batches_exhausted": True, "imported": imported,
            "coverage": {f"{spec}/{model}": len(batches) for (spec, model), batches in covered.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exchange", type=Path)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--take", type=int, default=6, choices=range(1, 9))
    args = parser.parse_args()
    try:
        status = pick(args.exchange.resolve(), args.runs, args.take)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"error: {error}\n")
    print(json.dumps(status, ensure_ascii=False, indent=2))
