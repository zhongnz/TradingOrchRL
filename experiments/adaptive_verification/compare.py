"""Offline replay of the graded pilot only. No model calls, training or policy selection."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from collect import (AUDIT, DIAGNOSTIC, FOLLOWUP, PILOT, RESULTS, REV, REVISED,
                     analyse, frozen_prompt, require, trace)

PUBLIC_METRICS = Path(__file__).with_name("pilot_metrics.csv")
FIELDS = ("loss", "api_usd", "duration_ms", "credits", "tokens", "tool_failures",
          "filing_reads", "empty_filing_reads", "passed", "items", "data_calls")


def load(path: Path):
    return json.loads(path.read_text())


def replay(qid, sessions, followup=False, diagnostic=False):
    out = RESULTS / f"Q{qid}"
    queue = load(out / "grading.json")
    grades = load(out / "grades.json")
    require(grades["question_id"] == qid, f"Grade ID mismatch: Q{qid}")
    key = load(out / "key.private.json")
    require(set(key) == set(queue["answers"]) == set(grades["answers"])
            and sorted(key.values()) == list("ABC"), f"Invalid grading key: Q{qid}")
    arms = {}
    draft = None
    directories = dict.fromkeys("ABC", out)
    if followup or diagnostic:
        directories["B2"] = FOLLOWUP / out.name
    if diagnostic:
        directories["D"] = DIAGNOSTIC / out.name
    for arm, directory in directories.items():
        label = f"Q{qid} {arm}"
        rows = trace(directory, arm)
        summary = load(directory / f"{arm}.summary.json")
        require(summary["revision"] == REV and summary["version"] == "1.0.3"
                and summary["reasoning"] == "medium" and summary.get("question_id", qid) == qid,
                f"Configuration mismatch: {label}")
        report = analyse(rows, summary["exit_code"])
        require(not report["flags"] and report.items() <= summary.items(), f"Invalid trace: {label}")
        require(report["session"] not in sessions, f"Reused session: {label}")
        sessions.add(report["session"])
        events = [row["event"] for row in rows]
        question = queue["question"]
        prompt = question
        if arm == "D":
            prompt = frozen_prompt(qid, question)
            calls = [e["name"] for e in events if e["type"] == "tool.called" and e["kind"] == "data"]
            require(summary["data_calls"] == calls, f"Data calls mismatch: {label}")
        if arm in ("B", "B2"):
            instruction = REVISED if arm == "B2" else AUDIT
            prompt = instruction + json.dumps(dict(question=question, draft=draft["answer"],
                                                   citations=draft.get("sources", [])))
        require([e["question"] for e in events if e["type"] == "turn.started"] == [prompt]
                and hashlib.sha256(prompt.encode()).hexdigest() == summary["prompt_sha256"],
                f"Prompt mismatch: {label}")
        answer = next(e for e in events if e["type"] == "turn.completed")
        if arm == "A":
            draft = answer
        if arm in ("B2", "D"):
            grade = load(directory / "grade.json")
            require(grade["question_id"] == qid and grade["answer_sha256"] ==
                    hashlib.sha256(answer["answer"].encode()).hexdigest(), f"Answer mismatch: {label}")
        else:
            idx = next(i for i, a in key.items() if a == arm)
            require(queue["answers"][idx] == answer["answer"], f"Answer mismatch: {label}")
            grade = grades["answers"][idx]
        failed = grade["failed"]
        require(grade["loss"] == int(bool(failed)) and grade["evidence"]
                and len(failed) == len(set(failed))
                and all(1 <= n <= len(queue["rubric"]) for n in failed),
                f"Inconsistent grade: {label}")
        before, after = summary["data_before"], summary["data_after"]
        require(before["resets_at"] == after["resets_at"] and before["used"] <= after["used"],
                f"Check credit interval: {label}")
        usage = report["usage"]
        section_calls = {e["call"] for e in events if e["type"] == "tool.called"
                         and e["name"] == "filing_section"}
        empty = sum(e["type"] == "tool.completed" and e["call"] in section_calls
                    and e["summary"] == "0 characters" for e in events)
        arms[arm] = dict(loss=grade["loss"], failed=failed, api_usd=report["api_usd_estimate"],
                         duration_ms=report["duration_ms"], credits=after["used"] - before["used"],
                         tokens=usage["inputTokens"] + usage["outputTokens"],
                         tool_failures=report["failed_tools"], filing_reads=report["filing_reads"],
                         empty_filing_reads=empty)
        if diagnostic:
            arms[arm].update(items=len(queue["rubric"]), passed=len(queue["rubric"]) - len(failed))
            arms[arm]["data_calls"] = sum(e["type"] == "tool.called" and e["kind"] == "data"
                                          for e in events)
    return paired(qid, arms)


def paired(qid, arms):
    pair = dict(question_id=qid, arms=arms, delta_loss=arms["A"]["loss"] - arms["B"]["loss"])
    if "B2" in arms:
        pair["audit_gain"] = arms["B"]["loss"] - arms["B2"]["loss"]
    return pair


def export_metrics(pairs, path):
    """Allowlist only numeric measurements; never publish traces or grading text."""
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("question_id", "arm", *FIELDS))
        for pair in pairs:
            for arm, metrics in pair["arms"].items():
                values = [metrics[k] for k in FIELDS]
                require(all(isinstance(x, (int, float)) for x in values), "Non-numeric metric")
                writer.writerow([pair["question_id"], arm, *(round(x, 8) for x in values)])


def published_pairs(path):
    by_question = {qid: {} for qid in PILOT}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            qid, arm = int(row["question_id"]), row["arm"]
            require(qid in by_question and arm not in by_question[qid], "Unexpected or duplicate run")
            metrics = {k: (float if k in ("api_usd", "credits") else int)(row[k]) for k in FIELDS}
            require(0 <= metrics["passed"] <= metrics["items"] and metrics["items"] > 0
                    and metrics["loss"] == int(metrics["passed"] < metrics["items"]),
                    f"Inconsistent item score: Q{qid} {arm}")
            by_question[qid][arm] = metrics
    for qid, arms in by_question.items():
        require(set(arms) == {"A", "B", "C", "B2", "D"}, f"Incomplete Q{qid}")
        require(len({m["items"] for m in arms.values()}) == 1, f"Item counts differ: Q{qid}")
    return [paired(qid, arms) for qid, arms in by_question.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1c", action="store_true", help="Include revised audits")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--phase1d", action="store_true", help="Replay all five arms with private packets")
    mode.add_argument("--published", action="store_true", help="Use public CSV without private logs")
    mode.add_argument("--export-csv", type=Path, help="Export all validated runs to a new CSV")
    args = parser.parse_args()
    diagnostic = args.phase1d or args.published or args.export_csv is not None
    followup = args.phase1c or diagnostic
    if args.published:
        pairs = published_pairs(PUBLIC_METRICS)
    else:
        sessions = set()
        pairs = [replay(qid, sessions, followup, diagnostic) for qid in PILOT]
        if args.export_csv:
            export_metrics(pairs, args.export_csv)
    for pair in pairs:
        print(json.dumps(pair))
    groups = {"A": ["A"], "AB": ["A", "B"], "C": ["C"], "ABC": ["A", "B", "C"]}
    if followup:
        groups.update({"B2": ["B2"], "A+B2": ["A", "B2"]})
        if diagnostic:
            groups["D"] = ["D"]
        groups["All"] = list(pairs[0]["arms"])
    for label, group in groups.items():
        # Both audits are incremental to A. Count A once in the collection total.
        runs = [p["arms"][arm] for p in pairs for arm in group]
        totals = {k: round(sum(r[k] for r in runs), 8)
                  for k in ("api_usd", "duration_ms", "credits", "tokens", "tool_failures")}
        if label not in ("ABC", "All"):
            totals["correct"] = sum(1 - p["arms"][group[-1]]["loss"] for p in pairs)
            if diagnostic:
                for k in ("passed", "items"):
                    totals[k] = sum(p["arms"][group[-1]][k] for p in pairs)
        if diagnostic:
            totals["data_calls"] = sum(r["data_calls"] for r in runs)
        print(label, json.dumps(totals))
    selected = [p for p in pairs if p["arms"]["A"]["tool_failures"]
                or p["arms"]["A"]["empty_filing_reads"]]
    cost = sum(p["arms"]["A"]["api_usd"] for p in pairs) + sum(p["arms"]["B"]["api_usd"] for p in selected)
    correct = sum(1 - p["arms"]["A"]["loss"] for p in pairs) + sum(p["delta_loss"] for p in selected)
    print("Failure-or-empty rule:", [p["question_id"] for p in selected], round(cost, 8), correct)
    print("A → B:", {f"{a} → {b}": sum((p["arms"]["A"]["loss"], p["arms"]["B"]["loss"])
                                        == (i, j) for p in pairs)
                     for i, a in enumerate(("pass", "fail")) for j, b in enumerate(("pass", "fail"))})
    if followup:
        print("B → B2:", {name: sum(p["audit_gain"] == delta for p in pairs)
                          for name, delta in (("gain", 1), ("unchanged", 0), ("regression", -1))})


if __name__ == "__main__":
    main()
