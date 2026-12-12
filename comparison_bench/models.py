"""Subscription-only OpenAI runs and the existing loopback model adapter."""

import json
import os
from pathlib import Path
import subprocess
import tempfile


def run_subscription(prompt, model, timeout, effort):
    env = os.environ.copy()
    env.pop("OPENAI_API_KEY", None)
    env.pop("CODEX_API_KEY", None)

    with tempfile.TemporaryDirectory(prefix="comparison-codex-") as directory:
        reply = Path(directory) / "answer.json"
        command = [
            "codex", "exec", "--ignore-user-config", "--ephemeral", "--skip-git-repo-check",
            "--sandbox", "read-only", "-c", 'approval_policy="never"',
            "-c", 'forced_login_method="chatgpt"', "-c", 'web_search="disabled"',
            "-c", f'model_reasoning_effort="{effort}"', "--model", model, "--json",
            "--color", "never", "-o", str(reply), "-",
        ]
        process = subprocess.run(
            command, cwd=directory, input=prompt, env=env, text=True, capture_output=True,
            timeout=timeout,
        )
        events = []
        for line in process.stdout.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict):
                events.append(event)
        diagnostics = [
            event.get("message") or event.get("error", {}).get("message")
            for event in events if event.get("type") in {"error", "turn.failed"}
        ]
        if process.returncode or not reply.is_file():
            last = "; ".join(str(item) for item in diagnostics if item)
            raise RuntimeError(
                f"Codex exited {process.returncode}: {last[-1800:] or process.stderr[-1800:]}"
            )
        completed = [event for event in events if event.get("type") == "turn.completed"]
        usage = completed[-1].get("usage", {}) if completed else {}
        items = [event.get("item", {}) for event in events if event.get("type") == "item.completed"]
        tool_types = [item["type"] for item in items if item.get("type") in {
            "command_execution", "mcp_tool_call", "web_search", "file_change", "collab_tool_call",
        }]
        return reply.read_text(encoding="utf-8"), {
            "model": model, "effort": effort, "usage": usage, "tool_types": tool_types,
        }
