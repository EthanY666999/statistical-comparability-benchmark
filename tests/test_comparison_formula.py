from decimal import Decimal
import unittest

from comparison_bench.dataset import measurement_aliases, prompt_for_batch
from comparison_bench.formula import evaluate_formula
from comparison_bench.metrics import score_program


class FormulaTest(unittest.TestCase):
    def setUp(self):
        self.case = {
            "id":"growth-case", "family":"growth", "question":"What is the aggregate?",
            "numeric_target":"New amount, rounded to one decimal place",
            "evidence":[
              {"id":"ea","text":"Observed A 12.15","url":"https://example.gov/a"},
              {"id":"eb","text":"Observed B 3.10","url":"https://example.gov/b"},
              {"id":"ex","text":"Other observation 15.3","url":"https://example.gov/x"},
            ],
            "measurements":[
              {"id":"a","evidence_id":"ea","unit":"million people","value":"12.15","meaning":"Observed A"},
              {"id":"b","evidence_id":"eb","unit":"million people","value":"3.10","meaning":"Observed B"},
              {"id":"x","evidence_id":"ex","unit":"million people","value":"15.3","meaning":"Other observation"},
            ],
            "gold":{"verdict":"valid","repair":"none","required_evidence_groups":[["ea"],["eb"]],
                    "numeric_result":{"value":"15.3","abs_tol":"0"}},
        }
        refs = {item["id"]: alias for alias,item in measurement_aliases(self.case).items()}
        self.formula = {"op":"round","args":[{"op":"add","args":[{"ref":refs["a"]},{"ref":refs["b"]}]},{"const":"1"}]}

    def test_decimal_rounded_sum(self):
        result,used=evaluate_formula(self.formula,measurement_aliases(self.case))
        self.assertEqual(result,Decimal("15.3"))
        self.assertEqual(len(used),2)
        grade=score_program(self.case,{"verdict":"valid","repair":"none","evidence_ids":["ea","eb"],"formula":self.formula})
        self.assertTrue(grade["strict_pass"])

    def test_unanchored_constant_and_zero_division_rejected(self):
        for expr in ({"const":"100"},{"op":"div","args":[{"ref":"m01"},{"const":"0"}]}):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                evaluate_formula(expr,measurement_aliases(self.case))

    def test_numeric_match_from_unjustified_observation_fails(self):
        alias=next(alias for alias,item in measurement_aliases(self.case).items() if item["id"]=="x")
        grade=score_program(self.case,{"verdict":"valid","repair":"none","evidence_ids":["ea","eb"],"formula":{"ref":alias}})
        self.assertTrue(grade["checks"]["numeric_result"])
        self.assertFalse(grade["checks"]["formula_provenance"])
        self.assertFalse(grade["strict_pass"])

    def test_program_and_direct_share_the_same_packet(self):
        a=prompt_for_batch([self.case],"full","direct")
        b=prompt_for_batch([self.case],"full","program")
        self.assertEqual(a.split("\n\n",3)[-1],b.split("\n\n",3)[-1])
        self.assertNotIn("numeric_result\"",a)


if __name__=="__main__":
    unittest.main()
