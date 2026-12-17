"""Offline pilot replay. No model calls, training or policy selection."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from collect import (AUDIT, DIAGNOSTIC, FOLLOWUP, MODEL, NATIVE_MAX, NATIVE_TAURIC, PILOT, RESULTS,
                     REV, REVISED, TAURIC_MODEL, analyse, frozen_prompt, max_step_exception,
                     require, trace)

PUBLIC_METRICS = Path(__file__).with_name("pilot_metrics.csv")
NATIVE_METRICS = Path(__file__).with_name("native_metrics.csv")
FIELDS = ("loss", "api_usd", "duration_ms", "credits", "tokens", "tool_failures",
          "filing_reads", "empty_filing_reads", "passed", "items", "data_calls")
NATIVE_FIELDS = (*FIELDS, "ai_credits", "reasoning_tokens", "step_caps", "token_caps")


def load(path: Path):
    return json.loads(path.read_text())


def resource_metrics(events, summary):
    """Charge resources identically for scored and excluded attempts."""
    before, after = summary["data_before"], summary["data_after"]
    require(before["resets_at"] == after["resets_at"] and before["used"] <= after["used"],
            "Check data credit interval")
    usage = summary["usage"]
    sections = {e["call"] for e in events if e["type"] == "tool.called"
                and e["name"] == "filing_section"}
    empty = sum(e["type"] == "tool.completed" and e["call"] in sections
                and e["summary"] == "0 characters" for e in events)
    return dict(api_usd=summary["api_usd_estimate"], duration_ms=summary["duration_ms"],
                credits=after["used"] - before["used"],
                tokens=usage["inputTokens"] + usage["outputTokens"],
                tool_failures=summary["failed_tools"], filing_reads=summary["filing_reads"],
                empty_filing_reads=empty)


def replay(qid, sessions, followup=False, diagnostic=False, native=None):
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
    if native:
        directories[native] = {"E": NATIVE_TAURIC, "F": NATIVE_MAX}[native] / out.name
    for arm, directory in directories.items():
        label = f"Q{qid} {arm}"
        rows = trace(directory, arm)
        summary = load(directory / f"{arm}.summary.json")
        effort = {"E": "provider-default", "F": "max"}.get(arm, "medium")
        if arm == "F":
            require(summary["options"] == ["--model", MODEL, "--reasoning", "max",
                                           "--limit", "question.tokens=2000000", "--json"],
                    f"Unexpected CLI settings: {label}")
        require(summary["revision"] == REV and summary["version"] == "1.0.3"
                and summary["reasoning"] == effort and summary.get("question_id", qid) == qid,
                f"Configuration mismatch: {label}")
        report = analyse(rows, summary["exit_code"], TAURIC_MODEL if arm == "E" else MODEL)
        require(not report["flags"] and report.items() <= summary.items(), f"Invalid trace: {label}")
        require(report["session"] not in sessions, f"Reused session: {label}")
        sessions.add(report["session"])
        events = [row["event"] for row in rows]
        question = queue["question"]
        prompt = question
        if arm == "D":
            prompt = frozen_prompt(qid, question)
        if arm in ("D", "E", "F"):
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
        if arm in ("B2", "D", "E", "F"):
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
        arms[arm] = dict(loss=grade["loss"], failed=failed, **resource_metrics(events, summary))
        if diagnostic or native:
            arms[arm].update(items=len(queue["rubric"]), passed=len(queue["rubric"]) - len(failed))
            arms[arm]["data_calls"] = sum(e["type"] == "tool.called" and e["kind"] == "data"
                                          for e in events)
        if native:
            arms[arm]["reasoning_tokens"] = report["usage"]["reasoningTokens"]
        if arm == "E":
            ai, end = summary["ai_before"], summary["ai_after"]
            require(ai["resets_at"] == end["resets_at"] and not ai["held"] and not end["held"]
                    and ai["allowance"] - ai["used"] >= 1000 and end["used"] > ai["used"],
                    f"Check AI credit interval: {label}")
            arms[arm]["ai_credits"] = round(end["used"] - ai["used"], 6)
    return paired(qid, arms)


def private_native(native):
    """Validate native traces; retain capped attempts without assigning them scores."""
    sessions, attempts = set(), {}
    exceptions = 0
    root = NATIVE_TAURIC if native == "E" else NATIVE_MAX
    model = TAURIC_MODEL if native == "E" else MODEL
    if native == "F":
        sessions.update(load(path)["session"] for path in NATIVE_TAURIC.glob("Q*/E.summary.json"))
    graded_count = 0
    for qid in PILOT:
        directory = root / f"Q{qid}"
        graded = (directory / "grade.json").exists()
        arms = replay(qid, sessions, diagnostic=True, native=native if graded else None)["arms"]
        if graded:
            require(qid == PILOT[graded_count + exceptions], f"Gap in Phase 1{native} grades")
            graded_count += 1
            arms[native].update(step_caps=0, token_caps=0)
            attempts[qid] = arms
        elif (directory / f"{native}.jsonl").exists():
            path = directory / f"{native}.summary.json"
            if not path.exists():
                print(f"Pending Q{qid} {native}: no completed summary")
                continue
            summary = load(path)
            if not summary["flags"]:
                print(f"Pending Q{qid} {native}: ungraded")
                continue
            rows = trace(directory, native)
            report = analyse(rows, summary["exit_code"], model)
            require(report["flags"] and report.items() <= summary.items(),
                    f"Review missing grade or inconsistent exception: Q{qid}")
            require(report["session"] not in sessions, f"Reused session: Q{qid} {native}")
            sessions.add(report["session"])
            require([r["event"]["question"] for r in rows if r["event"]["type"] == "turn.started"]
                    == [load(RESULTS / directory.name / "grading.json")["question"]],
                    f"Prompt mismatch: Q{qid} {native}")
            if native == "F":
                allowed = max_step_exception(qid, summary)
                require(qid != 11 or allowed, "Q11 Max exception no longer matches")
                if allowed:
                    require(qid == PILOT[graded_count + exceptions], "Gap before Max exception")
                    exceptions += 1
            ai_credits = None
            if native == "E":
                before, after = summary["ai_before"], summary["ai_after"]
                require(before["resets_at"] == after["resets_at"] and not after["held"]
                        and before["used"] <= after["used"], "Review excluded credit interval")
                ai_credits = round(after["used"] - before["used"], 6)
            events = [r["event"] for r in rows]
            arms[native] = dict(
                loss=None, passed=None, items=None, ai_credits=ai_credits,
                reasoning_tokens=report["usage"]["reasoningTokens"],
                data_calls=sum(e["type"] == "tool.called" and e["kind"] == "data" for e in events),
                step_caps=report["notices"].count("cap_steps"),
                token_caps=report["notices"].count("cap_tokens"),
                **resource_metrics(events, summary))
            attempts[qid] = arms
    return attempts


def export_native(path):
    """Export only numeric measurements, leaving ungraded scores blank."""
    runs = {arm: private_native(arm) for arm in ("E", "F")}
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("question_id", "arm", *NATIVE_FIELDS))
        for arm, attempts in runs.items():
            for qid, arms in attempts.items():
                values = [arms[arm].get(k) for k in NATIVE_FIELDS]
                require(all(x is None or isinstance(x, (int, float)) for x in values), "Non-numeric metric")
                writer.writerow([qid, arm, *(None if x is None else round(x, 8) for x in values)])


def published_native(native):
    baseline = {p["question_id"]: p["arms"] for p in published_pairs(PUBLIC_METRICS)}
    attempts = {}
    with NATIVE_METRICS.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["arm"] != native:
                continue
            qid = int(row["question_id"])
            require(qid in baseline and qid not in attempts, "Unexpected or duplicate native attempt")
            metrics = {}
            for k in NATIVE_FIELDS:
                cast = float if k in ("credits", "ai_credits", "api_usd") else int
                metrics[k] = cast(row[k]) if row[k] else None
            blanks = {"api_usd"} if native == "E" else {"ai_credits"}
            if metrics["step_caps"] or metrics["token_caps"]:
                blanks.update(("loss", "passed", "items"))
            require({k for k, v in metrics.items() if v is None} == blanks,
                    f"Unexpected missing or scored capped value: Q{qid} {native}")
            if metrics["loss"] is not None:
                require(0 <= metrics["passed"] <= metrics["items"] == baseline[qid]["A"]["items"]
                        and metrics["loss"] == int(metrics["passed"] < metrics["items"]),
                        f"Inconsistent native score: Q{qid} {native}")
            attempts[qid] = {**baseline[qid], native: metrics}
    require(tuple(attempts) == (PILOT[:3] if native == "E" else PILOT), "Incomplete native export")
    return attempts


def native_comparison(native, published):
    """Compare matched questions only; keep excluded attempts in resource totals."""
    attempts = published_native(native) if published else private_native(native)
    labels = ("A", "E") if native == "E" else ("A", "C", "F")
    matched = []
    for qid, arms in attempts.items():
        row = arms[native]
        if row["loss"] is None:
            print(f"Excluded Q{qid} {native}: step caps={row['step_caps']}, token caps={row['token_caps']}")
        else:
            matched.append(arms)
            print(json.dumps({"question_id": qid, **{a: arms[a] for a in labels}}))
    require(matched, f"No graded Phase 1{native} answers")
    print(f"Matched questions: {len(matched)}/{len(PILOT)}")
    for arm in labels:
        runs = [m[arm] for m in matched]
        fields = [k for k in FIELDS if k not in ("loss", "api_usd")]
        fields.append("ai_credits" if arm == "E" else "api_usd")
        if native == "F" and (not published or arm == "F"):
            fields.append("reasoning_tokens")
        totals = {k: round(sum(r[k] for r in runs), 8) for k in fields}
        totals["correct"] = sum(1 - r["loss"] for r in runs)
        print(arm, json.dumps(totals))
    runs = [arms[native] for arms in attempts.values()]
    price = "ai_credits" if native == "E" else "api_usd"
    print("All-pass deliveries / resolved attempts:", f'{sum(r["loss"] == 0 for r in runs)}/{len(runs)}')
    print("Including exclusions:", json.dumps({
        k: round(sum(r[k] for r in runs), 8)
        for k in (price, "duration_ms", "credits", "tokens", "reasoning_tokens", "filing_reads")
    }))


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
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--escalation", action="store_true", help="Evaluate 30 grouped release decisions")
    phase.add_argument("--simple", action="store_true", help="Grade and evaluate the separate numerical pilot")
    phase.add_argument("--phase1f", action="store_true", help="Compare native Luna medium and max")
    phase.add_argument("--phase1e", action="store_true", help="Compare native Tauric and Luna on graded pairs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--phase1d", action="store_true", help="Replay all five arms with private packets")
    mode.add_argument("--published", action="store_true", help="Use public CSV without private logs")
    mode.add_argument("--export-escalation", action="store_true", help="Export numeric results after private replay")
    mode.add_argument("--export-csv", type=Path, help="Export the original 25 measurements to a new CSV")
    mode.add_argument("--export-native-csv", type=Path, help="Export native E/F attempts to a new CSV")
    args = parser.parse_args()
    if args.escalation:
        if args.phase1c or args.phase1d or args.export_csv or args.export_native_csv:
            parser.error("Use --escalation alone, with --published or with --export-escalation")
        from escalation.evaluate import run
        run(args.published, args.export_escalation)
        return
    if args.export_escalation:
        parser.error("--export-escalation requires --escalation")
    if args.simple:
        if args.phase1c or args.phase1d or args.export_csv or args.export_native_csv:
            parser.error("Use --simple alone or with --published")
        from simple_benchmark.evaluate import evaluate
        evaluate(args.published)
        return
    if args.phase1e or args.phase1f:
        if args.phase1c or args.phase1d or args.export_csv or args.export_native_csv:
            parser.error("Use --phase1e or --phase1f alone or with --published")
        native_comparison("F" if args.phase1f else "E", args.published)
        return
    if args.export_native_csv:
        export_native(args.export_native_csv)
        return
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
