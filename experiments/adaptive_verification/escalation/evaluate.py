"""Offline replay. The live research and P4 entry points are separate."""
import csv
import json
import os

import numpy as np

from collect import ESCALATION, RESULTS, escalation_inputs, require
from escalation.decide import ROOT, decisions
from escalation.policies import numerical
from simple_benchmark.evaluate import as_csv, freeze, jsonl, private_rows, read_metrics

OUTPUT = RESULTS / "escalation"


def read_decisions(path):
    with path.open(newline="") as f:
        return [{k: v if k == "id" else float(v) if k in ("tau", "api_usd") else
                 int(v) if v else None for k, v in row.items()} for row in csv.DictReader(f)]


def validate(rows, calls, spec):
    require([r["id"] for r in rows] == spec["order"], "Missing or reordered research rows")
    for r in rows:
        require(r["arm"] == "A" and r["loss"] in (0, 1) and r["delivered"] in (0, 1)
                and (r["delivered"] or r["loss"]) and not r["recovery"]
                and r["api_usd"] >= 0 and r["total_tokens"] == r["input_tokens"] + r["output_tokens"]
                and 0 <= r["empty_filing_reads"] <= r["filing_reads"], "Bad research row")
    expected = [(r["id"], t) for r in rows if r["delivered"] for t in spec["tau"]]
    require([(c["id"], c["tau"]) for c in calls] == expected, "P4 coverage or order mismatch")
    for c in calls:
        require(c["escalate"] in (0, 1) and c["invalid"] in (0, 1)
                and c["escalate"] >= c["invalid"] and c["api_usd"] >= 0
                and c["input_tokens"] >= c["cached_tokens"] >= 0 and c["output_tokens"] >= 0,
                "Invalid controller record")


def ratio(num, den):
    return round(float(num/den), 8) if den else None


def score(actions, loss, research, controller, review, tau):
    """P2 uses expected counts, not a single random draw. Costs are totals except J."""
    n, withheld = len(actions), float(actions.sum())
    caught = float(actions @ loss)
    escaped = float(loss.sum() - caught)
    estimate = review * withheld
    total = research + controller + estimate
    return dict(accepted=n-withheld, escalated=withheld, intercepted=caught, escaped=escaped,
                coverage=ratio(n-withheld, n), selective_risk=ratio(escaped, n-withheld),
                recall=ratio(caught, loss.sum()), precision=ratio(caught, withheld),
                model_usd=round(research+controller, 8), controller_usd=round(controller, 8),
                assumed_review_usd=round(estimate, 10), scenario_usd=round(total, 10),
                objective=round((total + review/tau * escaped)/n, 12))


def evaluate(rows, calls, spec, questions):
    validate(rows, calls, spec)
    states = np.array([[r[k] for k in spec["state_from_A"]] for r in rows], dtype=float)
    loss = np.array([r["loss"] for r in rows])
    delivered = np.array([r["delivered"] for r in rows], dtype=bool)
    folds = np.array([q["fold"] for q in questions])
    trained, fits = numerical(states, loss, folds, delivered, spec)
    research = float(sum(r["api_usd"] for r in rows))
    rule = (states[:, 0] > 0) | (states[:, 2] > 0)
    scores, predictions = [], []
    for tau in spec["tau"]:
        p4 = {c["id"]: c for c in calls if c["tau"] == tau}
        controller = sum(c["api_usd"] for c in p4.values())
        actions = {"P0": np.zeros(len(rows)), "P1": np.ones(len(rows)),
                   "P2": np.full(len(rows), 0.5), "P3": rule,
                   "P4": np.array([p4[r["id"]]["escalate"] if r["delivered"] else 1 for r in rows]),
                   "P8": loss, **{p: a for (t, p), a in trained.items() if t == tau}}
        actions = {p: np.where(delivered, a, 1) for p, a in sorted(actions.items())}
        for p, a in actions.items():
            result = score(a, loss, research, controller if p == "P4" else 0,
                           spec["review_usd"], tau)
            scores.append(dict(tau=tau, policy=p, **result))
        for i, row in enumerate(rows):
            predictions.append(dict(id=row["id"], fold=folds[i], tau=tau, loss=loss[i],
                                    **{p: a[i] for p, a in actions.items()}))
    return scores, predictions, fits


def run(published=False, export=False):
    spec, questions = escalation_inputs()
    if published:
        rows = read_metrics(ESCALATION / "research.csv")
        calls = read_decisions(ESCALATION / "decisions.csv")
    else:
        os.umask(0o077)
        rows = private_rows(spec, questions)
        calls = decisions(spec, questions)
    scores, predictions, fits = evaluate(rows, calls, spec, questions)
    # Descriptive breakdown only. Never a fifth feature or an action override.
    if published:
        with (ESCALATION / "outcomes.csv").open() as f:
            outcomes = [dict(id=r["id"], unavailable=int(r["unavailable"])) for r in csv.DictReader(f)]
    else:
        grades = map(json.loads, (ROOT / "grades.jsonl").read_text().splitlines())
        outcomes = [dict(id=g["id"], unavailable=int(g["reason"] == "abstain")) for g in grades]
    require([o["id"] for o in outcomes] == spec["order"] and
            all(0 <= o["unavailable"] <= r["loss"] for o, r in zip(outcomes, rows)),
            "Outcome decomposition inconsistent with grades")
    outputs = {"research.csv": rows, "decisions.csv": calls, "policy_results.csv": scores,
               "predictions.csv": predictions, "outcomes.csv": outcomes}
    if not published:
        OUTPUT.mkdir(exist_ok=True, parents=True)
        freeze(OUTPUT / "fits.jsonl", jsonl(fits))
        for name, records in outputs.items():
            freeze(OUTPUT / name, as_csv(records))
            if export:
                freeze(ESCALATION / name, as_csv(records))
    else:
        for name, records in outputs.items():
            require((ESCALATION / name).read_text() == as_csv(records), f"Replay differs: {name}")
    print(json.dumps(dict(questions=len(rows), errors=sum(r["loss"] for r in rows),
                          unavailable=sum(o["unavailable"] for o in outcomes),
                          decisions=len(calls), invalid=sum(c["invalid"] for c in calls),
                          collection_usd=round(float(sum(r["api_usd"] for r in rows)) +
                                               sum(c["api_usd"] for c in calls), 8))))
    print(as_csv(scores), end="")
