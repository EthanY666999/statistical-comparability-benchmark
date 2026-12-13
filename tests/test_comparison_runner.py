import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from comparison_bench import budget
from comparison_bench.__main__ import _run_batch
from comparison_bench.dataset import evidence_aliases, prompt_for_batch
from comparison_bench.transport import parse_answer, run_local


def case_row(case_id):
    return {
        "id": case_id,
        "family": "official-table",
        "question": "Does this calculation work?",
        "evidence": [
            {"id": "table", "text": "The reported observations are consistent.", "url": "https://example.gov/table"},
            {"id": "note-context", "text": "The report is available in large print.", "url": "https://example.gov/table"},
        ],
        "gold": {"verdict": "valid", "required_evidence_groups": [["table"]], "repair": "none"},
        "annotation_note": "The calculation uses the same series.",
    }


class RunnerTests(unittest.TestCase):
    def args(self, directory):
        return argparse.Namespace(
            backend="codex",
            view="full",
            ledger=Path(directory) / "budget.sqlite",
            pro_cap=3,
            model="gpt-6-luna",
            effort="low",
            timeout=5,
            output=Path(directory),
        )

    @patch("comparison_bench.__main__.run_subscription")
    def test_present_cases_are_scored_when_batch_omits_another(self, backend):
        a, b = case_row("one"), case_row("two")
        needed = next(key for key, item in evidence_aliases(a).items() if item["id"] == "table")
        backend.return_value = (
            json.dumps({"one": {"verdict": "valid", "evidence_ids": [needed], "repair": "none"}}), {}
        )
        with TemporaryDirectory() as directory:
            rows = _run_batch(self.args(directory), "edge", 1, [a, b])
            record = json.loads((Path(directory) / "call-001.json").read_text())
        self.assertTrue(rows[0]["score"]["strict_pass"])
        self.assertFalse(rows[1]["score"]["strict_pass"])
        self.assertIn("parse_error", rows[1])
        self.assertEqual(record["batch_envelope_error"]["missing_case_ids"], ["two"])

    @patch("comparison_bench.__main__.run_subscription")
    def test_tool_policy_failure_is_a_model_failure(self, backend):
        backend.return_value = ('{"verdict":"valid"}', {"tool_types": ["web_search"], "usage": {"input_tokens": 5}})
        with TemporaryDirectory() as directory:
            args = self.args(directory)
            [row] = _run_batch(args, "policy", 1, [case_row("one")])
            usage = budget.summary(args.ledger)["models"]
        self.assertNotIn("execution_error", row)
        self.assertIn("model_violation", row)
        self.assertFalse(row["score"]["checks"]["verdict"])
        self.assertEqual(usage[0]["input_tokens_reported"], 5)

    @patch("comparison_bench.__main__.run_subscription")
    def test_response_cannot_use_internal_evidence_ids(self, backend):
        backend.return_value = (
            '{"verdict":"valid","evidence_ids":["table"],"repair":"none"}', {}
        )
        with TemporaryDirectory() as directory:
            [row] = _run_batch(self.args(directory), "raw", 1, [case_row("one")])
        self.assertTrue(row["score"]["checks"]["verdict"])
        self.assertFalse(row["score"]["checks"]["format"])

    def test_budget_reservations_enforce_limit_concurrently(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "budget.sqlite"

            def attempt(index):
                try:
                    budget.reserve(path, str(index), "gpt-6-luna", 3)
                except RuntimeError:
                    return False
                return True

            with ThreadPoolExecutor(max_workers=8) as pool:
                accepted = sum(pool.map(attempt, range(12)))
            self.assertEqual(accepted, 3)
            self.assertEqual(budget.summary(path)["subscription_calls_reserved"], 3)

    def test_markdown_and_numeric_json_validation(self):
        self.assertEqual(parse_answer("\x60\x60\x60json\n{\"result\":1.5}\n\x60\x60\x60"), {"result": 1.5})
        for body in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":1e400}'):
            with self.subTest(body=body), self.assertRaises(ValueError):
                parse_answer(body)

    def test_batch_prompt_uses_one_response_envelope(self):
        first, second = case_row("one"), case_row("two")
        batch_prompt = prompt_for_batch([first, second], "full")
        self.assertEqual(batch_prompt.count("Return exactly one JSON object"), 1)
        self.assertIn('"one":', batch_prompt)
        self.assertIn('"two":', batch_prompt)
        self.assertNotIn("note-context", batch_prompt)

    @patch("comparison_bench.__main__.run_subscription")
    def test_matched_verdict_views_keep_task_and_case_ids_fixed(self, backend):
        cases = [case_row("internal-one"), case_row("internal-two")]
        cases[0]["numeric_target"] = "An answer used only in the joint condition."
        cases[0]["measurements"] = [
            {"id": "amount", "evidence_id": "table", "value": "2", "unit": "count", "meaning": "Reported amount"},
        ]
        prompts = {view: prompt_for_batch(cases, view, opaque_case_ids=True, verdict_only=True)
                   for view in ("full", "question-only")}
        full_header, full_packet = prompts["full"].rsplit("\n\n", 1)
        masked_header, masked_packet = prompts["question-only"].rsplit("\n\n", 1)
        self.assertEqual(full_header, masked_header)
        full = json.loads(full_packet)
        masked = json.loads(masked_packet)
        self.assertEqual(list(full), ["q01", "q02"])
        self.assertEqual(masked, {key: {"proposed_analysis": row["proposed_analysis"]} for key, row in full.items()})
        self.assertIn("source_excerpts", full["q01"])
        self.assertIn("measurements", full["q01"])
        self.assertNotIn("numeric_result_requested", full["q01"])
        backend.return_value = (json.dumps({key: {"verdict": "valid"} for key in full}), {})
        with TemporaryDirectory() as directory:
            for view, prompt in prompts.items():
                args = self.args(directory)
                args.view, args.verdict_only, args.opaque_case_ids = view, True, True
                rows = _run_batch(args, view, 1, cases)
                self.assertEqual([row["score"]["checks"] for row in rows], [{"format": True, "verdict": True}] * 2)
                self.assertEqual(backend.call_args.args[0], prompt)

    @patch("comparison_bench.__main__.run_subscription")
    def test_opaque_batch_keys_keep_cases_and_evidence_aligned(self, backend):
        first = case_row("identifier-with-task-hint")
        second = case_row("another-identifier")
        cases = [first, second]
        visible = prompt_for_batch(cases, "full")
        opaque = prompt_for_batch(cases, "full", opaque_case_ids=True)
        self.assertEqual(opaque, visible.replace(first["id"], "q01").replace(second["id"], "q02"))
        evidence_id = next(
            alias for alias, item in evidence_aliases(first).items() if item["id"] == "table"
        )
        backend.return_value = (
            json.dumps({"q01": {"verdict": "valid", "evidence_ids": [evidence_id], "repair": "none"}}), {}
        )
        with TemporaryDirectory() as directory:
            args = self.args(directory)
            args.opaque_case_ids = True
            rows = _run_batch(args, "opaque", 1, cases)
            record = json.loads((Path(directory) / "call-001.json").read_text())
        self.assertEqual(record["prompt"], opaque)
        self.assertEqual(record["batch_envelope_error"]["missing_case_ids"], [second["id"]])
        self.assertEqual(rows[0]["id"], first["id"])
        self.assertTrue(rows[0]["score"]["strict_pass"])

    def test_local_backend_rejects_non_loopback_url(self):
        with self.assertRaises(ValueError):
            run_local("test", "local", "https://api.example.com/v1", 30, 1)


if __name__ == "__main__":
    unittest.main()
