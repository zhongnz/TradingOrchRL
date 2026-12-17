"""Offline protocol, optimizer, isolation and accounting checks."""
import csv
import unittest

import numpy as np
from scipy.optimize import check_grad

from collect import ESCALATION, escalation_inputs, simple_prompt
from escalation.decide import decision_prompt, parse
from escalation.evaluate import evaluate, read_decisions, score
from escalation.policies import batch_loss, design, numerical, objective
from simple_benchmark.evaluate import as_csv, read_metrics


class EscalationTests(unittest.TestCase):
    def setUp(self):
        self.spec, self.questions = escalation_inputs()
        self.x = np.random.default_rng(5).normal(size=(30, 4))
        self.y = (self.x[:, 0] > 0.5).astype(int)
        self.folds = np.array([q["fold"] for q in self.questions])

    def test_groups_and_prompt_isolation(self):
        for q in self.questions:
            self.assertEqual({r["fold"] for r in self.questions if r["ticker"] == q["ticker"]},
                             {q["fold"]})
            a = simple_prompt(self.spec, q)
            self.assertEqual(a, q["question"] + "\n\n" + self.spec["suffix"].format(**q))
            metrics = dict.fromkeys(self.spec["state_from_A"], 2)
            b = decision_prompt(self.spec, q, "draft", {**metrics, "loss": "secret"}, 0.2)
            self.assertNotIn("secret", b)
            self.assertIn("tau = 0.2", b)
            self.assertNotIn(self.spec["ground_truth_sha256"], b)

    def test_fit_only_training(self):
        train, test, mu, sd = design(np.array([[2, 1], [2, 3]]), np.array([[5, 20]]))
        np.testing.assert_equal(mu, [2, 2])
        np.testing.assert_equal(sd, [0, 1])
        np.testing.assert_equal(train, [[0, -1, 1], [0, 1, 1]])
        np.testing.assert_equal(test, [[0, 18, 1]])

    def test_policy_objectives_and_gradients(self):
        x = np.column_stack((self.x, np.ones(30)))
        theta = np.arange(5)/10
        for tau in (*self.spec["tau"], None):
            def loss(w):
                return objective(w, x, self.y, self.spec["beta"], tau)
            self.assertLess(check_grad(lambda w: loss(w)[0], lambda w: loss(w)[1], theta), 1e-6)
            if tau is not None:
                # The grid and population searches must use exactly the same objective.
                self.assertAlmostEqual(batch_loss(theta[None], x, self.y, self.spec, tau)[0],
                                       loss(theta)[0])

    def test_no_cross_fold_leakage(self):
        delivered = np.ones(30, dtype=bool)
        flipped = np.where(self.folds == 1, 1-self.y, self.y)
        a, fits = numerical(self.x, self.y, self.folds, delivered, self.spec)
        b, other = numerical(self.x, flipped, self.folds, delivered, self.spec)
        self.assertEqual(len(fits), 36)
        self.assertEqual([r for r in fits if r["fold"] == 1], [r for r in other if r["fold"] == 1])
        for key in a:
            np.testing.assert_equal(a[key][self.folds == 1], b[key][self.folds == 1])

    def test_no_accepted_answers_and_inference_charges(self):
        y = np.array([1, 0])
        withheld = score(np.ones(2), y, 0.02, 0.004, 0.01, 0.2)
        self.assertIsNone(withheld["selective_risk"])
        self.assertEqual(withheld["objective"], 0.022)
        accepted = score(np.zeros(2), y, 0.02, 0.004, 0.01, 0.2)
        self.assertEqual(accepted["objective"], 0.037)
        self.assertIsNone(accepted["precision"])
        self.assertEqual(accepted["selective_risk"], 0.5)
        self.assertIsNone(score(np.zeros(2), 0*y, 0.02, 0, 0.01, 0.2)["recall"])

    def test_invalid_controller_and_tool_use(self):
        events = [dict(type="thread.started", thread_id="A"),
                  dict(type="item.completed", item=dict(type="agent_message", text="Maybe")),
                  dict(type="turn.completed", usage=dict(input_tokens=50, output_tokens=2,
                                                        cached_input_tokens=20))]
        sessions = set()
        row = parse(events, sessions)
        self.assertEqual((row["invalid"], row["escalate"]), (1, 1))
        self.assertGreater(row["api_usd"], 0)
        with self.assertRaises(SystemExit):
            parse(events, sessions)
        events[1]["item"]["type"] = "web_search"
        with self.assertRaises(SystemExit):
            parse(events, set())

    def test_missing_draft_and_p4_coverage(self):
        rows, calls = [], []
        for i, q in enumerate(self.questions):
            rows.append(dict(id=q["id"], arm="A", delivered=int(i > 0), loss=int(i == 0),
                             api_usd=0.01, total_tokens=15, input_tokens=10, output_tokens=5,
                             recovery=0, failed_tools=0, filing_reads=1, empty_filing_reads=0))
            if i:
                calls.extend(dict(id=q["id"], tau=t, escalate=0, invalid=0, api_usd=0.001,
                                  input_tokens=5, output_tokens=1, cached_tokens=0)
                             for t in self.spec["tau"])
        scores, predictions, _ = evaluate(rows, calls, self.spec, self.questions)
        self.assertEqual(len(scores), 30)
        self.assertEqual(len(predictions), 90)
        self.assertTrue(all(r["escaped"] == 0 for r in scores))
        self.assertTrue(all(r["controller_usd"] == 0.029 for r in scores if r["policy"] == "P4"))
        with self.assertRaises(SystemExit):
            evaluate(rows, calls[:-1], self.spec, self.questions)

    def test_public_findings(self):
        rows = read_metrics(ESCALATION / "research.csv")
        calls = read_decisions(ESCALATION / "decisions.csv")
        scores, preds, _ = evaluate(rows, calls, self.spec, self.questions)
        self.assertEqual(as_csv(scores), (ESCALATION / "policy_results.csv").read_text())
        self.assertEqual(as_csv(preds), (ESCALATION / "predictions.csv").read_text())
        with (ESCALATION / "outcomes.csv").open() as stream:
            abstained = {r["id"] for r in csv.DictReader(stream) if int(r["unavailable"])}
        errors = {r["id"] for r in rows if r["loss"]}
        self.assertEqual(len(abstained), 7)
        self.assertEqual(errors - abstained, {"E28"})
        self.assertTrue(all(r["P5"] == r["P6"] for r in preds))
        self.assertEqual(len(calls), 90)
        for tau in self.spec["tau"]:
            actual = [r for r in scores if r["tau"] == tau and r["policy"] != "P8"]
            best = min(actual, key=lambda r: r["objective"])
            self.assertEqual((best["policy"], best["accepted"], best["intercepted"]), ("P3", 20, 8))


if __name__ == "__main__":
    unittest.main()
