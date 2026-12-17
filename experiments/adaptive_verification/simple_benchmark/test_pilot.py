"""Offline checks only. No private evidence, agent runs or network access."""
import json
import unittest
from decimal import Decimal as D
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from collect import AUDIT, MODEL, SIMPLE, collect_simple, simple_inputs, simple_prompt, simple_record
from simple_benchmark.evaluate import (extract, feasibility, grade, pair_rows, pilot_summary,
                                       policies, read_metrics)


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.spec, self.questions = simple_inputs()
        self.scales = self.spec["grading"]["units"]
        self.key = dict(ticker="XYZ", period="2023-09-30", metric="RATE",
                        target="25.00", tolerance="0.01", unit="PERCENT")

    def test_unfrozen_reference_stops_before_cli(self):
        with TemporaryDirectory() as tmp, patch("collect.PRIVATE", Path(tmp)), \
                patch("collect.subprocess.check_output") as cli:
            with self.assertRaisesRegex(SystemExit, "Missing frozen"):
                collect_simple()
            (Path(tmp) / "ground_truth.jsonl").write_text("{}\n")
            with self.assertRaisesRegex(SystemExit, "Ground truth changed"):
                collect_simple()
            cli.assert_not_called()

    def test_prompts_are_question_only_or_frozen_audit(self):
        for q in self.questions:
            prompt = simple_prompt(self.spec, q)
            draft = {"answer": "example", "sources": [{"id": "e1"}], "usage": {"inputTokens": 42}}
            verifier = simple_prompt(self.spec, q, draft)
            self.assertTrue(verifier.startswith(AUDIT))
            self.assertEqual(json.loads(verifier[len(AUDIT):]),
                             dict(question=prompt, draft="example", citations=draft["sources"]))
            self.assertEqual(simple_prompt(self.spec, q, {}), self.spec["recovery"] + prompt)

    def test_tolerance_and_identity(self):
        value = extract("RESULT | XYZ | 2023-09-30 | RATE | 2,501 | BPS")
        self.assertEqual(grade(value, self.key, self.scales)[0], 0)
        for field, wrong in dict(ticker="ABC", period="2022-09-30", metric="OTHER",
                                 number="2501.01", unit="USD_M").items():
            self.assertEqual(grade({**value, field: wrong}, self.key, self.scales)[0], 1)
        dollars = dict(self.key, unit="USD_M", target="5")
        self.assertEqual(grade(dict(value, number="0.005", unit="USD_B"), dollars, self.scales)[0], 0)

    def test_no_guessing(self):
        line = "RESULT | XYZ | 2023-09-30 | RATE | 25 | PERCENT"
        for answer in [line + "\n" + line, "25 percent", line.replace("25", "25–26")]:
            self.assertIsNone(extract(answer))
        for answer in ["", line.replace("25", "UNAVAILABLE")]:
            self.assertEqual(grade(extract(answer), self.key, self.scales)[0], 1)

    def test_specialist_cap_does_not_delete_answer(self):
        usage = {"inputTokens": 10, "outputTokens": 2}
        events = [{"type": "turn.started", "question": "q"},
                  {"type": "agent.started", "agent": "main", "model": MODEL},
                  {"type": "notice", "code": "cap_steps"},
                  {"type": "agent.capped", "cap": "steps"},
                  {"type": "model.step.completed", "usage": usage},
                  {"type": "turn.completed", "usage": usage, "answer": "value"}]
        rows = [dict(session="s", event=e) for e in events]
        report, result = simple_record(rows, 0, "q")
        self.assertEqual(report["flags"], ["cap"])
        self.assertTrue(report["delivered"])
        self.assertEqual(result["answer"], "value")
        failed, result = simple_record(rows[:-1], 3, "q")
        self.assertFalse(failed["delivered"])
        self.assertGreater(failed["api_usd_estimate"], 0)
        self.assertEqual(result, {})

    def test_paired_states_and_oracle(self):
        rows = []
        for i, (a, b) in enumerate([(1, 0), (0, 1), (1, 1), (0, 0), (1, 0)]):
            for arm, loss in (("A", a), ("B", b)):
                n = 10 if arm == "A" else 900
                rows.append(dict(id=self.spec["order"][i], arm=arm, loss=loss, api_usd=D("0.01"),
                                 failed_tools=0 if arm == "A" else 1, filing_reads=0,
                                 empty_filing_reads=0, total_tokens=n, input_tokens=n-2,
                                 output_tokens=2, delivered=1, recovery=0))
        pairs = pair_rows(rows, self.spec)
        self.assertTrue(all(p["total_tokens"] == 10 and p["failed_tools"] == 0 for p in pairs))
        scores = policies(pairs, self.spec)
        result = feasibility(pairs, scores, self.spec)
        self.assertEqual(pilot_summary(pairs, scores)["transitions"],
                         dict(both_correct=1, corrected=2, both_incorrect=1, harmed=1))
        self.assertEqual(result["oracle_verify"], ["Q01", "Q05"])
        self.assertEqual(result["allocation_value"], D("0.016"))
        self.assertEqual(result["objectives"]["P0"], result["objectives"]["P3"])
        self.assertEqual(result["decision"], "pause")  # all four features collapsed
        tie = next(r for r in scores if r["policy"] == "P8" and r["lambda_usd"] == D("0.01"))
        self.assertEqual(tie["verification_rate"], 0)
        with self.assertRaises(SystemExit):
            pair_rows(rows[:-1], self.spec)

    def test_published_pilot(self):
        pairs = pair_rows(read_metrics(SIMPLE / "pilot_metrics.csv"), self.spec)
        scores = policies(pairs, self.spec)
        summary = pilot_summary(pairs, scores)
        self.assertEqual(summary["transitions"],
                         dict(both_correct=4, corrected=0, both_incorrect=1, harmed=0))
        self.assertEqual([r["allocation_value"] for r in summary["objectives_by_penalty"]], [0] * 5)
        result = feasibility(pairs, scores, self.spec)
        self.assertEqual(result["decision"], "pause")
        self.assertEqual(result["objectives"]["P0"], D("0.018947392"))
        self.assertEqual(result["objectives"]["P1"], D("0.026147876"))
        self.assertEqual(result["constant_features"], ["empty_filing_reads"])


if __name__ == "__main__":
    unittest.main()
