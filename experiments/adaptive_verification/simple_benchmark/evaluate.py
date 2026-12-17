"""Offline grading and full-information feasibility checks, not policy training."""
from collections import Counter
import csv
from decimal import Decimal as D
import hashlib
import io
import json
import os
import re
import secrets
from statistics import mean, pstdev

from collect import (PRIVATE, RESULTS, SIMPLE, prior_sessions, require, simple_inputs, simple_prompt,
                     trace, validate_simple)

OUTPUT = RESULTS / "simple_benchmark"
NUMBER = re.compile(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?")
MONEY = {"USD", "USD_K", "USD_M", "USD_B"}
FIELDS = ("id", "arm", "loss", "api_usd", "input_tokens", "output_tokens", "cached_tokens",
          "cache_write_tokens", "reasoning_tokens", "total_tokens", "credits", "duration_ms",
          "wall_ms", "failed_tools", "filing_reads", "empty_filing_reads", "data_calls",
          "specialists", "step_caps", "token_caps", "delivered", "recovery", "exit_code")


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def freeze(path, text):
    """An offline replay can verify existing artifacts, never silently replace them."""
    if path.exists():
        require(path.read_text() == text, f"Frozen output differs: {path.name}")
    else:
        with path.open("x") as stream:
            stream.write(text)


def jsonl(rows):
    return "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)


def as_csv(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def extract(answer):
    """Return an explicit scalar record, an abstention, or None for blind review."""
    if not answer.strip():
        return {"status": "missing"}
    lines = [line.strip(" \t`*_").replace("−", "-") for line in answer.splitlines()]
    records = [s for s in lines if re.match(r"^RESULT\s*\|", s, re.I)]
    if len(records) != 1:
        return None
    parts = [part.strip().upper() for part in records[0].split("|")]
    if len(parts) != 6:
        return None
    _, ticker, period, metric, number, unit = parts
    if number == "UNAVAILABLE":
        return {"status": "abstain"}
    if not NUMBER.fullmatch(number):
        return None
    return dict(status="value", ticker=ticker, period=period, metric=metric,
                number=number.replace(",", ""), unit=unit)


def grade(record, key, scales):
    if record["status"] != "value":
        return 1, record["status"]
    for field in ("ticker", "period", "metric"):
        if record[field] != key[field]:
            return 1, field
    src, dst = record["unit"], key["unit"]
    if src not in scales or (src in MONEY) != (dst in MONEY):
        return 1, "unit"
    value = D(record["number"]) * D(scales[src]) / D(scales[dst])
    missed = abs(value - D(key["target"])) > D(key["tolerance"])
    return int(missed), "outside_tolerance" if missed else "pass"


def blind_review(pending, root):
    """Reviewer sees only opaque IDs, questions and answer text. No numerical key."""
    if not pending:
        return {}
    queue = root / "review.jsonl"
    mapping = root / "review_map.json"
    if not queue.exists():
        secrets.SystemRandom().shuffle(pending)
        ids = {secrets.token_hex(8): row for row in pending}
        freeze(mapping, json.dumps({i: r["ref"] for i, r in ids.items()}))
        freeze(queue, jsonl([dict(id=i, question=r["question"], answer=r["answer"])
                             for i, r in ids.items()]))
    path = root / "review_decisions.json"
    require(path.exists(), f"Blind transcription needed: {queue} → review_decisions.json")
    decisions = json.loads(path.read_text())
    ids = json.loads(mapping.read_text())
    require(set(ids) == set(decisions) and set(ids.values()) == {r["ref"] for r in pending},
            "Review coverage mismatch")
    locked = {}
    for i, line in decisions.items():
        record = {"status": "ambiguous"} if line is None else extract(line)
        require(record is not None, f"Invalid transcription: {i}")
        locked[ids[i]] = record
    freeze(root / "review_lock.sha256", digest(path.read_text()))
    return locked


def measurements(qid, arm, loss, s):
    u = s["usage"]
    values = (qid, arm, loss, D(str(round(s["api_usd_estimate"], 8))),
              u["inputTokens"], u["outputTokens"], u.get("cacheReadTokens", 0),
              u.get("cacheWriteTokens", 0), u.get("reasoningTokens", 0),
              u["inputTokens"] + u["outputTokens"],
              D(str(s["data_after"]["used"])) - D(str(s["data_before"]["used"])),
              s["duration_ms"] if s["duration_ms"] is not None else s["wall_ms"], s["wall_ms"],
              s["failed_tools"], s["filing_reads"], s["empty_filing_reads"], s["data_calls"],
              s["specialists"], s["step_caps"], s["token_caps"], int(s["delivered"]),
              int(s["recovery"]), s["exit_code"])
    return dict(zip(FIELDS, values, strict=True))


def private_rows(spec, questions):
    escalation = spec["id"] == "escalation-v1"
    root = PRIVATE / "escalation" if escalation else PRIVATE
    sessions = prior_sessions(escalation)
    answers, pending, summaries, records = [], [], {}, {}
    for q in questions:
        qid, draft = q["id"], None
        directory = root / "traces" / qid
        for arm in spec["arms"]:
            prompt = simple_prompt(spec, q, draft)
            s = json.loads((directory / f"{arm}.summary.json").read_text())
            require(s["recovery"] == (arm == "B" and not draft.get("answer", "").strip()),
                    "Unexpected recovery status")
            draft = validate_simple(spec, qid, arm, trace(directory, arm), s, prompt, sessions)
            answer = draft.get("answer", "")
            ref = f"{qid}:{arm}:{digest(answer)}"
            summaries[ref] = s
            answers.append(dict(id=qid, arm=arm, answer=answer, sha256=digest(answer)))
            record = extract(answer)
            if record is None:
                pending.append(dict(ref=ref, question=simple_prompt(spec, q), answer=answer))
            else:
                records[ref] = record
    freeze(root / "answers.jsonl", jsonl(answers))
    reviewed = blind_review(pending, root)
    records.update(reviewed)
    raw = (root / "ground_truth.jsonl").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == spec["ground_truth_sha256"], "Ground truth changed")
    keys = {row["id"]: row for row in map(json.loads, raw.splitlines())}
    require(list(keys) == spec["order"], "Key order mismatch")
    grades, rows = [], []
    for ref, summary in summaries.items():
        qid, arm, sha = ref.split(":")
        loss, reason = grade(records[ref], keys[qid], spec["grading"]["units"])
        grades.append(dict(id=qid, arm=arm, answer_sha256=sha, extracted=records[ref],
                           reviewed=ref in reviewed, loss=loss, reason=reason))
        rows.append(measurements(qid, arm, loss, summary))
    freeze(root / "grades.jsonl", jsonl(grades))
    return rows


def read_metrics(path):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == list(FIELDS), "Unexpected pilot schema")
        return [{k: v if k in ("id", "arm") else D(v) if k in ("api_usd", "credits") else int(v)
                 for k, v in row.items()} for row in reader]


def pair_rows(rows, spec):
    require([(r["id"], r["arm"]) for r in rows] ==
            [(qid, arm) for qid in spec["order"] for arm in spec["arms"]], "Missing or reordered arm")
    for r in rows:
        require(r["loss"] in (0, 1) and r["api_usd"] >= 0 and (r["delivered"] or r["loss"])
                and r["total_tokens"] == r["input_tokens"] + r["output_tokens"]
                and 0 <= r["empty_filing_reads"] <= r["filing_reads"], "Invalid run metrics")
    pairs = []
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        require(not a["recovery"] and b["recovery"] == 1 - a["delivered"], "Recovery mismatch")
        pairs.append(dict(id=a["id"], **{k: a[k] for k in spec["state_from_A"]},
                          cost_a=a["api_usd"], cost_b=b["api_usd"], loss_a=a["loss"],
                          loss_b=b["loss"], benefit=a["loss"] - b["loss"], recovery=b["recovery"]))
    return pairs


def policies(pairs, spec):
    """Exact mixtures. The oracle uses both losses; the rule only sees A."""
    n = len(pairs)
    costs = sum(p["cost_a"] for p in pairs)
    output = []
    for penalty in map(D, spec["lambdas_usd"]):
        oracle = [int(penalty * p["benefit"] > p["cost_b"]) for p in pairs]
        choices = {"P0": [0] * n, "P1": [1] * n,
                   **{f"P2_{rate}": [D(rate)] * n for rate in spec["random_rates"]},
                   "P3": [int(bool(p["failed_tools"] or p["empty_filing_reads"])) for p in pairs],
                   "P8": oracle}
        for name, actions in choices.items():
            cost = costs + sum(a * p["cost_b"] for a, p in zip(actions, pairs))
            loss = sum(p["loss_a"] - D(a) * p["benefit"] for a, p in zip(actions, pairs))
            output.append(dict(lambda_usd=penalty, policy=name, verification_rate=sum(map(D, actions))/n,
                               accuracy=1-loss/n, failure_rate=loss/n, total_usd=cost,
                               mean_usd=cost/n, objective=(cost + penalty * loss)/n,
                               cost_change_pct_vs_accept=round(100*(cost/costs-1), 4) if costs else None))
    return output


def feasibility(pairs, scores, spec):
    penalty = D(spec["primary_lambda_usd"])
    gate = spec["gate"]
    j = {r["policy"]: r["objective"] for r in scores if r["lambda_usd"] == penalty}
    fixed = min(j["P0"], j["P1"])
    gain = fixed - j["P8"]
    relative = gain / fixed if fixed else D(0)
    verify = [penalty * p["benefit"] > p["cost_b"] for p in pairs]
    features = spec["state_from_A"]
    states = {tuple(p[k] for k in features) for p in pairs}
    varying, separated = [], []
    for k in features:
        values = [p[k] for p in pairs]
        sd = pstdev(values)
        if sd:
            varying.append(k)
            if any(verify) and not all(verify):
                groups = [mean(x for x, v in zip(values, verify) if v == flag) for flag in (0, 1)]
                if abs(groups[0] - groups[1]) >= 0.5 * sd:
                    separated.append(k)
    counts = dict(economical_corrections=sum(verify), initial_passes=sum(1-p["loss_a"] for p in pairs),
                  distinct_states=len(states), varying_features=len(varying),
                  separated_features=len(separated), relative_oracle_gain=relative)
    failed = [k for k, v in counts.items() if v < D(gate["min_" + k])]
    return dict(primary_lambda_usd=penalty, objectives=j, allocation_value=gain, **counts,
                oracle_verify=[p["id"] for p, v in zip(pairs, verify) if v],
                constant_features=[k for k in features if k not in varying],
                separated=separated, failed_gates=failed, decision="pause" if failed else "expand")


def pilot_summary(pairs, scores):
    counts = Counter((p["loss_a"], p["loss_b"]) for p in pairs)
    transitions = dict(both_correct=counts[0, 0], corrected=counts[1, 0],
                       both_incorrect=counts[1, 1], harmed=counts[0, 1])
    objectives = {}
    for row in scores:
        if row["policy"] in ("P0", "P1", "P8"):
            objectives.setdefault(row["lambda_usd"], {})[row["policy"]] = row["objective"]
    grid = [dict(lambda_usd=penalty, **j, allocation_value=min(j["P0"], j["P1"]) - j["P8"])
            for penalty, j in objectives.items()]
    return dict(transitions=transitions, objectives_by_penalty=grid)


def evaluate(published):
    os.umask(0o077)
    spec, questions = simple_inputs()
    rows = read_metrics(SIMPLE / "pilot_metrics.csv") if published else private_rows(spec, questions)
    pairs = pair_rows(rows, spec)
    scores = policies(pairs, spec)
    result = feasibility(pairs, scores, spec)
    if not published:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        for name, data in (("pilot_metrics", rows), ("paired_metrics", pairs), ("policy_results", scores)):
            freeze(OUTPUT / f"{name}.csv", as_csv(data))
        freeze(OUTPUT / "decision.json", json.dumps(result, default=str, indent=2) + "\n")
    for p in pairs:
        print(json.dumps(p, default=str))
    print(json.dumps({**result, **pilot_summary(pairs, scores)}, default=str, indent=2))
