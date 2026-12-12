"""Publish a single authorized Claude round and print the desktop handoff text."""

import argparse
import fcntl
import json
from pathlib import Path
import re
import sys


ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,119}\Z")
FINAL = {"completed", "complete", "done", "blocked", "quota_blocked", "failed", "cancelled"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dispatch(exchange, command_id, version, model, view, batches, interface=None):
    for label, value in (("command ID", command_id), ("version", version), ("model ID", model)):
        if not ID.fullmatch(value):
            raise ValueError(f"Invalid {label}.")
    manifest = read_json(exchange / "spec" / version / "manifest.json")
    available = {batch["batch_id"] for batch in manifest["batches"]}
    if manifest["spec_version"] != version or manifest["view"] != view:
        raise ValueError("Command version and view must match the published specification.")
    if not batches or len(batches) != len(set(batches)) or set(batches) - available:
        raise ValueError("Choose distinct batch IDs from the published specification.")
    control = exchange / "control"
    commands, statuses = control / "commands", control / "status"
    commands.mkdir(parents=True, exist_ok=True)
    statuses.mkdir(exist_ok=True)
    command = {
        "command_id": command_id, "spec_version": version, "model_id": model,
        "view": view, "batch_ids": batches,
    }
    if interface is not None:
        command["interface"] = interface
    if interface == "claude_code_desktop_subagent":
        command["route"] = "subagent"
        command["reasoning_effort"] = manifest["model_settings"]["reasoning_effort_requested"]
    destination = commands / f"{command_id}.json"
    with (control / ".dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if destination.exists():
            if read_json(destination) != command:
                raise ValueError("That command ID already authorizes a different round.")
            return None
        for path in sorted(commands.glob("*.json")):
            previous = read_json(path)
            if any(previous[key] != command[key] for key in ("spec_version", "model_id", "view")):
                continue
            overlap = set(previous["batch_ids"]) & set(batches)
            if not overlap:
                continue
            state_path = statuses / path.name
            if not state_path.exists():
                raise ValueError(f"{path.stem} already authorizes {sorted(overlap)} and has no final status.")
            state = read_json(state_path)
            stage = str(state.get("status", state.get("state", ""))).lower()
            if state.get("command_id") != path.stem or stage not in FINAL:
                raise ValueError(f"{path.stem} has no final status for {sorted(overlap)}.")
            completed = set(state.get("completed_batch_ids", state.get("batches_completed", [])))
            remaining = set(state.get("remaining_batch_ids", state.get("batches_remaining", [])))
            if overlap & completed or not overlap.issubset(remaining):
                raise ValueError(f"{path.stem} does not authorize retrying {sorted(overlap)}.")
        temporary = destination.with_suffix(".pending")
        temporary.write_text(json.dumps(command, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(destination)
    return f"请读取 {destination}。只执行该命令列出的批次，交付后回到待命。"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exchange", type=Path)
    parser.add_argument("--command-id", required=True)
    parser.add_argument("--spec-version", default="scb-120-v1.0.0-opaque-direct")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--view", default="full")
    parser.add_argument("--batch-ids", nargs="+", required=True)
    parser.add_argument("--interface", choices=("claude_code_desktop_subagent", "claude_code_cli"))
    args = parser.parse_args()
    try:
        message = dispatch(args.exchange.resolve(), args.command_id, args.spec_version,
                           args.model_id, args.view, args.batch_ids, args.interface)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    if message is not None:
        print(message)
    else:
        print("Command already exists. Read its status before requesting any new action.", file=sys.stderr)
