"""Regression coverage for statistical-comparability prompts and grading."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from comparison_bench import __main__ as cli
from comparison_bench.dataset import evidence_aliases, load_cases, prompt_for
from comparison_bench.metrics import score, summarize


class ComparisonMetricsTest(unittest.TestCase):
    def setUp(self):
        self.solar = "solar-output-stable-id"
        self.total = "total-output-stable-id"
        self.precision = "precision-policy-stable-id"
        self.retail = "retail-sales-stable-id"
        self.case = {
            "id": "annual-generation",
            "family": "electricity",
            "question": "Can we divide the annual solar generation by all generation to get its share?",
            "numeric_target": "Solar share of annual electricity generation, in percent.",
            "evidence": [
                {"id": self.solar, "text": "Annual national solar generation was 2 TWh.",
                 "url": "https://example.org/generation#solar"},
                {"id": self.total, "text": "Annual national generation in the same release was 200 TWh.",
                 "url": "https://example.org/generation#total"},
                {"id": self.precision, "text": "The generation table reports energy in TWh.",
                 "url": "https://example.org/generation#method"},
            ],
            "gold": {
                "verdict": "valid",
                "required_evidence_groups": [[self.solar], [self.total]],
                "optional_evidence_ids": [self.precision],
                "repair": "none",
                "numeric_result": {"value": "1.00", "abs_tol": "0.05"},
            },
            "annotation_note": "The generation measures cover the same period and scope.",
        }
        self.distractor = {
            "id": self.retail,
            "text": "National retail electricity sales that year were 198 TWh.",
            "url": "https://example.org/electricity-sales#total",
        }
        self.answer = {"verdict": "valid", "repair": "none", "result": 1,
                       "evidence_ids": [self.solar, self.total]}

    def test_full_prompt_scrambles_evidence_with_opaque_case_aliases(self):
        case = {**self.case, "evidence": self.case["evidence"] + [self.distractor]}
        aliases = evidence_aliases(case)
        prompt = prompt_for(case, "full")

        self.assertEqual(list(aliases), ["e01", "e02", "e03", "e04"])
        self.assertNotEqual(
            [item["id"] for item in aliases.values()],
            [item["id"] for item in case["evidence"]],
        )
        self.assertEqual(aliases, evidence_aliases({**case, "evidence": case["evidence"][::-1]}))
        for alias, item in aliases.items():
            self.assertIn(f'"id": "{alias}"', prompt)
            self.assertIn(item["text"], prompt)
            self.assertNotIn(item["id"], prompt)

        alias_to_id = {alias: item["id"] for alias, item in aliases.items()}
        raw_answer = {**self.answer, "evidence_ids": [
            alias for alias, item_id in alias_to_id.items() if item_id in self.answer["evidence_ids"]
        ]}
        self.assertTrue(score(case, cli._map_evidence(raw_answer, alias_to_id))["strict_pass"])
        literal_ids = cli._map_evidence(self.answer, alias_to_id)
        self.assertFalse(score(case, literal_ids)["checks"]["format"])

    def test_optional_evidence_passes_but_credible_distractor_fails(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "case.jsonl"
            overlay = Path(directory) / "distractors.jsonl"
            path.write_text(json.dumps(self.case) + "\n", encoding="utf-8")
            overlay.write_text(json.dumps({
                "id": self.case["id"], "evidence": [self.distractor],
            }) + "\n", encoding="utf-8")
            case, = load_cases([path], distractor_paths=[overlay])

        optional = self.answer["evidence_ids"] + [self.precision]
        self.assertTrue(score(case, {**self.answer, "evidence_ids": optional})["strict_pass"])
        with_distractor = score(case, {**self.answer, "evidence_ids": optional + [self.retail]})
        self.assertTrue(with_distractor["checks"]["format"])
        self.assertTrue(with_distractor["checks"]["evidence_coverage"])
        self.assertFalse(with_distractor["checks"]["evidence_precision"])
        self.assertFalse(with_distractor["strict_pass"])

    def test_numeric_tolerance_is_inclusive_and_requires_a_number(self):
        for value, expected in (
            (1, True), (0.95, True), (1.05, True), (0.949, False), (1.051, False),
            (True, False), ("1.00", False), (None, False),
        ):
            with self.subTest(value=value):
                result = score(self.case, {**self.answer, "result": value})
                self.assertEqual(result["checks"]["numeric_result"], expected)
                self.assertEqual(result["strict_pass"], expected)

    def test_unknown_numeric_value_requires_explicit_null(self):
        case = {
            **self.case,
            "evidence": self.case["evidence"][:1],
            "gold": {
                "verdict": "insufficient", "repair": "seek_metadata", "numeric_result": None,
                "required_evidence_groups": [[self.solar]],
            },
        }
        answer = {"verdict": "insufficient", "repair": "seek_metadata", "evidence_ids": [self.solar]}
        self.assertTrue(score(case, {**answer, "result": None})["strict_pass"])
        self.assertFalse(score(case, {**answer, "result": 1})["checks"]["numeric_result"])
        self.assertFalse(score(case, answer)["checks"]["numeric_result"])

    def test_question_only_scores_verdict_against_full_packet_gold(self):
        prompt = prompt_for(self.case, "question-only")
        self.assertIn(self.case["question"], prompt)
        self.assertNotIn(self.case["numeric_target"], prompt)
        self.assertNotIn(self.case["evidence"][0]["text"], prompt)
        matching = score(self.case, {"verdict": "valid"}, "question-only")
        different = score(self.case, {"verdict": "insufficient"}, "question-only")
        excess_fields = score(self.case, self.answer, "question-only")
        self.assertEqual(matching["checks"], {"format": True, "verdict": True})
        self.assertEqual(different["checks"], {"format": True, "verdict": False})
        self.assertEqual(excess_fields["checks"], {"format": False, "verdict": False})
        rows = [{"family": self.case["family"], "score": matching}]
        summary = summarize(rows, planned=1, view="question-only")
        self.assertEqual(summary["metric_target"], "agreement with the full-packet verdict")
        self.assertEqual(summary["verdict_rate_planned"], 1.0)
        self.assertNotIn("strict_rate_planned", summary)
        self.assertNotIn("numeric_target_accuracy", summary)

    def test_tool_violation_is_evaluated_but_transport_failure_is_not(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            args = SimpleNamespace(
                backend="local", model="mock", view="full", base_url="http://localhost:18731/v1",
                max_tokens=100, timeout=1, output=output,
            )
            aliases = evidence_aliases(self.case)
            response = json.dumps({**self.answer, "evidence_ids": [
                alias for alias, item in aliases.items() if item["id"] in self.answer["evidence_ids"]
            ]})
            outcomes = [(response, {}), (response, {"tool_types": ["command_execution"]}),
                        RuntimeError("local endpoint unavailable")]
            with patch.object(cli, "run_local", side_effect=outcomes):
                rows = [cli._run_batch(args, "mock", index, [self.case])[0] for index in range(1, 4)]

        self.assertTrue(rows[0]["score"]["strict_pass"])
        self.assertIn("model_violation", rows[1])
        self.assertNotIn("execution_error", rows[1])
        self.assertFalse(rows[1]["score"]["strict_pass"])
        self.assertIn("execution_error", rows[2])
        summary = summarize(rows, planned=4, view="full")
        self.assertEqual(summary["attempted"], 3)
        self.assertEqual(summary["not_attempted"], 1)
        self.assertEqual(summary["evaluated"], 2)
        self.assertEqual(summary["model_policy_violations"], 1)
        self.assertEqual(summary["execution_errors"], 1)
        self.assertEqual(summary["verdict_accuracy_evaluated"], 0.5)
        self.assertEqual(summary["verdict_rate_planned"], 0.25)
        self.assertEqual(summary["strict_pass_rate_evaluated"], 0.5)
        self.assertEqual(summary["strict_rate_planned"], 0.25)


if __name__ == "__main__":
    unittest.main()
