import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

from comparison_bench.dataset import prompt_for_batch


PROJECT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT / "scripts/import_claude_delivery.py"
VERSION = "scb-120-v1.0.0-opaque-direct"
MODEL = "claude-fixture"
COMMAND = "fixture-command"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return digest(data)


def write_json(path, value):
    return write(path, json.dumps(value).encode())


class ImportClaudeDeliveryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.study, self.exchange = root / "study", root / "exchange"
        self.output = root / "local-imports"
        frozen = self.study / "frozen-code"
        files = {}
        for original in (PROJECT / "comparison_bench").glob("*.py"):
            name = f"comparison_bench/{original.name}"
            files[name] = write(frozen / name, original.read_bytes())
        rows = [{
            "id": f"fixture-case-{i}", "family": "fixture", "question": f"Fixture question {i}",
            "evidence": [{"id": "anchor", "text": "Fixture evidence.", "url": "https://example.com/fixture"}],
            "measurements": [], "annotation_note": "Synthetic fixture.",
            "gold": {"verdict": "valid", "required_evidence_groups": [["anchor"]], "repair": "none"},
        } for i in range(4)]
        path = "comparison_bench/data/validation/fixture.jsonl"
        source = {path: write(frozen / path, ("\n".join(map(json.dumps, rows)) + "\n").encode())}
        freeze_hash = write_json(self.study / "freeze.json", {
            "data_sha256": source, "scoring_and_runner_sha256": files, "case_count": 4,
            "seed": 15, "batch_size": 2, "reasoning_effort": "low",
        })
        random.Random(15).shuffle(rows)
        manifest_batches, private_batches, self.prompts = [], [], {}
        spec = self.exchange / "spec" / VERSION
        for index in range(2):
            batch_id = f"{index + 1:03d}"
            chunk = rows[index * 2:index * 2 + 2]
            prompt_path = f"batches/{batch_id}.prompt.txt"
            raw = prompt_for_batch(chunk, "full", "direct", True).encode()
            self.prompts[batch_id] = raw
            manifest_batches.append({
                "batch_id": batch_id, "prompt_path": prompt_path, "prompt_sha256": write(spec / prompt_path, raw),
                "case_positions": [index * 2 + 1, index * 2 + 2], "visible_case_ids": ["q01", "q02"],
            })
            private_batches.append({
                "batch_id": batch_id, "case_ids": [c["id"] for c in chunk], "visible_case_ids": ["q01", "q02"],
            })
        self.manifest_hash = write_json(spec / "manifest.json", {
            "spec_version": VERSION, "view": "full", "numeric_mode": "direct", "expected_cases": 4,
            "expected_batches": 2, "cohorts": {"authored": 4, "wdi": 0}, "official_freeze_hash": freeze_hash,
            "model_visible_case_id_rule": "Position IDs.", "batches": manifest_batches,
            "model_settings": {"reasoning_effort_requested": "low", "timeout_seconds": 50, "tools": [],
                               "batch_size": 2, "case_order_seed": 15, "retries_policy": "Retry transport only."},
        })
        write_json(self.study / "exchange-mappings" / f"{VERSION}.json", {
            "spec_version": VERSION, "manifest_sha256": self.manifest_hash, "official_freeze_hash": freeze_hash,
            "source_hashes": source, "seed": 15, "batch_size": 2, "reasoning_effort": "low",
            "batches": private_batches,
        })
        self.authorize(["001"])

    def authorize(self, batches, command=COMMAND, route=None):
        write_json(self.exchange / "control" / "commands" / f"{command}.json", {
            "command_id": command, "spec_version": VERSION, "model_id": MODEL, "view": "full",
            "batch_ids": batches, **({"route": route} if route else {}),
        })

    def delivery(self, run, entries, command=COMMAND, tool_policy="disabled"):
        path = self.exchange / "deliveries" / VERSION / MODEL / run
        attempts = []
        for batch, number, reply, tools, init in entries:
            prefix = f"{batch}-{number}"
            envelope = [{"type": "system", "subtype": "init", "tools": [], "mcp_servers": []}] if init else []
            if reply is not None:
                envelope.append({"type": "result", "result": reply})
            else:
                envelope.append({"error": "fixture timeout"})
            route_metadata = {}
            if tool_policy == "read and return":
                read_path = (self.exchange / "spec" / VERSION / "batches" / f"{batch}.prompt.txt").resolve()
                route_metadata = {"model_read_path": str(read_path), "model_read_sha256": digest(self.prompts[batch])}
                contents = self.prompts[batch].decode()
                envelope = {"wrapper_instruction": "Fixture Read and hand back only.", "events": [
                    {"role": "assistant", "model": MODEL, "content": [
                        {"type": "tool_use", "id": "f-read", "name": "Read", "input": {"file_path": str(read_path)}}]},
                    {"role": "user", "content": [
                        {"type": "tool_result", "tool_use_id": "f-read", "content": contents}]},
                    {"role": "assistant", "model": MODEL, "content": [
                        {"type": "tool_use", "id": "f-hand", "name": "SubagentHandback", "input": {"message": reply}}]},
                    {"role": "user", "content": [
                        {"type": "tool_result", "tool_use_id": "f-hand", "content": "Fixture handed back."}]},
                ]}
            attempts.append({
                "batch_id": batch, "attempt": number, "status": "ok" if reply is not None else "transport_error",
                "request_path": f"{prefix}.request", "request_sha256": write(path / f"{prefix}.request", self.prompts[batch]),
                "response_path": f"{prefix}.response" if reply is not None else None,
                "response_sha256": write(path / f"{prefix}.response", reply.encode()) if reply is not None else None,
                "error": None if reply is not None else "fixture timeout", "tool_calls": tools,
                "provider_record_path": f"{prefix}.provider", "provider_record_sha256": write(
                    path / f"{prefix}.provider", (json.dumps(envelope) if isinstance(envelope, dict)
                                                else "\n".join(map(json.dumps, envelope)) + "\n").encode()),
                **route_metadata,
            })
        complete = {
            "spec_version": VERSION, "manifest_sha256": self.manifest_hash, "model_id": MODEL, "run_id": run,
            "command_id": command, "interface": "fixture Claude Code", "tool_policy": tool_policy,
            "provider_settings": {"requested_model": "fixture-alias", "resolved_model": MODEL,
                                  "reasoning_effort": "low", "max_output_tokens": None,
                                  "system_instructions": None, "settings_limitations": ["Fixture settings unavailable."]},
            "attempts": attempts,
        }
        write_json(path / "COMPLETE.json", complete)
        return path

    def call(self, run, *, verify=False):
        arguments = [sys.executable, str(SCRIPT), str(self.exchange), MODEL, run, "--study", str(self.study),
                     "--output-root", str(self.output), "--command-id", COMMAND]
        if verify:
            arguments.append("--verify-only")
        return subprocess.run(arguments, text=True, capture_output=True, cwd=PROJECT,
                              env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})

    def test_first_reply_partial_envelope_and_verified_tools(self):
        answer = {"verdict": "valid", "repair": "none", "evidence_ids": ["e01"]}
        self.delivery("trial", [
            ("001", 1, None, [], False),
            ("001", 2, json.dumps({"q01": answer}), [], True),
            ("001", 3, json.dumps({"q01": answer, "q02": answer}), [], True),
        ])
        checked = self.call("trial", verify=True)
        self.assertEqual(checked.returncode, 0, checked.stderr)
        self.assertFalse(self.output.exists())
        result = self.call("trial")
        self.assertEqual(result.returncode, 0, result.stderr)
        path = Path(json.loads(result.stdout)["directory"])
        scores = json.loads((path / "summary.json").read_text())
        self.assertEqual((scores["planned_cases"], scores["strict_correct"], scores["not_attempted"]), (4, 1, 3))
        self.assertEqual(scores["command_coverage"]["authorized_cases"], 2)
        self.assertEqual(scores["command_coverage"]["issued_cases"], 2)
        self.assertEqual(scores["attempts_after_first_reply"], 1)
        self.assertTrue(json.loads((path / "import-record.json").read_text())["closed_tool_policy_verified"])
        self.assertTrue(json.loads(self.call("trial").stdout)["already_imported"])
        self.delivery("supersede", [("001", 1, "{}", [], True)])
        self.assertIn("already has an accepted reply", self.call("supersede").stderr)

    def test_unauthorized_batch_bad_digest_and_symlink_are_rejected(self):
        self.delivery("unauthorized", [("002", 1, "{}", [], True)])
        result = self.call("unauthorized")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("outside the authorized command", result.stderr)
        tampered = self.delivery("tampered", [("001", 1, "{}", [], True)])
        (tampered / "001-1.request").write_bytes(b"changed bytes")
        result = self.call("tampered")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SHA-256 does not match", result.stderr)
        path = self.delivery("symlink", [("001", 1, "{}", [], True)])
        genuine = path / "001-1.request"
        escaped = path.parent / "external-file"
        shutil.move(genuine, escaped)
        genuine.symlink_to(escaped)
        self.assertNotEqual(self.call("symlink").returncode, 0)
        self.assertFalse(self.output.exists())

    def test_declared_closed_policy_alone_is_diagnostic(self):
        self.delivery("diagnostic", [("001", 1, "not JSON", [], False)])
        result = self.call("diagnostic")
        self.assertEqual(result.returncode, 0, result.stderr)
        path = Path(json.loads(result.stdout)["directory"])
        scores = json.loads((path / "summary.json").read_text())
        self.assertEqual(scores["parse_errors"], 2)
        self.assertFalse(json.loads((path / "import-record.json").read_text())["closed_tool_policy_verified"])

    def test_subagent_route_scores_reply_without_formal_eligibility(self):
        self.authorize(["001"], route="subagent")
        answer = {"verdict": "valid", "repair": "none", "evidence_ids": ["e01"]}
        tools = [{"name": "Read", "path": "batches/001.prompt.txt"}, {"name": "SubagentHandback"}]
        self.delivery("subagent", [("001", 1, json.dumps({"q01": answer, "q02": answer}), tools, False)],
                      tool_policy="read and return")
        result = self.call("subagent")
        self.assertEqual(result.returncode, 0, result.stderr)
        path = Path(json.loads(result.stdout)["directory"])
        scores = json.loads((path / "summary.json").read_text())
        config = json.loads((path / "config.json").read_text())
        call = json.loads((path / "call-001.json").read_text())
        record = json.loads((path / "import-record.json").read_text())
        self.assertEqual(scores["strict_correct"], 2)
        self.assertEqual(config["backend"], "claude-subagent-deviated")
        self.assertTrue(config["prompt_protocol"].endswith("-subagent-deviated"))
        self.assertFalse(config["formal_pairing_eligible"])
        self.assertEqual(call["subagent_deviations"]["tool_calls"], tools)
        self.assertNotIn("model_violation", call)
        self.assertEqual(record["closed_tool_policy_verified_successful_batches"], [])


if __name__ == "__main__":
    unittest.main()
