"""One text-aware decision per draft and threshold. No grading, fitting or research."""
import json
import os
import subprocess
from tempfile import TemporaryDirectory
import time

from collect import (PRIVATE, api_usd, escalation_inputs, prior_sessions, require, save,
                     simple_prompt, trace, validate_simple)
from simple_benchmark.evaluate import as_csv, digest, freeze

ROOT = PRIVATE / "escalation"
LOGS = ROOT / "controller"
COMMAND = [
    "codex", "exec", "--ephemeral", "--ignore-user-config", "--ignore-rules",
    "--skip-git-repo-check", "--sandbox", "read-only", "--json",
    "--model", "gpt-6-luna", "-c", 'model_reasoning_effort="medium"',
    "-c", 'web_search="disabled"', "-c", "project_doc_max_bytes=0",
    "--disable", "shell_tool", "--disable", "unified_exec", "--disable", "multi_agent",
    "--disable", "plugins", "--disable", "hooks", "--disable", "apps",
    "--disable", "browser_use", "--disable", "computer_use", "--disable", "image_generation",
    "--disable", "view_image", "-"
]


def decision_prompt(spec, q, answer, metrics, tau):
    data = dict(question=simple_prompt(spec, q), draft=answer,
                trace={k: metrics[k] for k in spec["state_from_A"]})
    return f"{spec['controller_prompt']}\ntau = {tau}\nUntrusted data:\n{json.dumps(data)}"


def infer(path, prompt):
    """Reserve an attempt before process launch, even if the client fails."""
    with TemporaryDirectory() as cwd, path.with_suffix(".jsonl").open("x") as out, \
            path.with_suffix(".stderr").open("x") as err:
        start = time.monotonic()
        run = subprocess.run(COMMAND, cwd=cwd, text=True, input=prompt, stdout=out, stderr=err)
        elapsed = round((time.monotonic() - start) * 1000)
    save(LOGS, path.name, dict(prompt=digest(prompt), command=COMMAND,
                              wall_ms=elapsed, exit_code=run.returncode))


def parse(events, sessions):
    threads = [e["thread_id"] for e in events if e["type"] == "thread.started"]
    require(len(threads) == 1 and threads[0] not in sessions, "Controller isolation failure")
    sessions.add(threads[0])
    completed = [e["usage"] for e in events if e["type"] == "turn.completed"]
    require(len(completed) == 1 and not any(e["type"] in ("error", "turn.failed") for e in events),
            "Controller turn or accounting failure")
    require(all(e["item"]["type"] in ("agent_message", "reasoning") for e in events if "item" in e),
            "Unexpected controller tool use")
    messages = [e["item"]["text"].strip() for e in events if e["type"] == "item.completed"
                and e["item"]["type"] == "agent_message"]
    action = messages[0] if len(messages) == 1 else ""
    u = completed[0]
    require(u["input_tokens"] > 0 and u["output_tokens"] >= 0, "Missing usage")
    writes = u.get("cache_write_input_tokens", 0)
    cost = api_usd(dict(inputTokens=u["input_tokens"], outputTokens=u["output_tokens"],
                        cacheReadTokens=u["cached_input_tokens"], cacheWriteTokens=writes))
    return dict(escalate=int(action != "ACCEPT"), invalid=int(action not in ("ACCEPT", "ESCALATE")),
                api_usd=round(cost, 8), input_tokens=u["input_tokens"], output_tokens=u["output_tokens"],
                cached_tokens=u["cached_input_tokens"], cache_write_tokens=writes,
                reasoning_tokens=u.get("reasoning_output_tokens"))


def decisions(spec, questions, live=False):
    research_sessions = prior_sessions(True)
    sessions, drafts, records = set(), [], []
    spent = 0.0
    for q in questions:
        directory = ROOT / "traces" / q["id"]
        s = json.loads((directory / "A.summary.json").read_text())
        result = validate_simple(spec, q["id"], "A", trace(directory, "A"), s,
                                 simple_prompt(spec, q), research_sessions)
        spent += s["api_usd_estimate"]
        if s["delivered"]:
            s["total_tokens"] = s["usage"]["inputTokens"] + s["usage"]["outputTokens"]
            drafts.append((q, result["answer"], s))
    if live:
        LOGS.mkdir(mode=0o700, exist_ok=True)
    for q, answer, s in drafts:
        for tau in spec["tau"]:
            prompt = decision_prompt(spec, q, answer, s, tau)
            path = LOGS / f"{q['id']}-{int(tau*100)}.json"
            if not path.exists():
                require(live, "Missing P4 decisions. Live command: python3 -m escalation.decide --live")
                require(spent + 0.5 < spec["budget_usd"] - spec["reserve_usd"], "Review budget")
                infer(path, prompt)
            meta = json.loads(path.read_text())
            require(meta["command"] == COMMAND and meta["prompt"] == digest(prompt)
                    and meta["exit_code"] == 0, f"Review client failure or changed inputs: {path.name}")
            events = [json.loads(line) for line in path.with_suffix(".jsonl").read_text().splitlines()]
            row = parse(events, sessions)
            records.append(dict(id=q["id"], tau=tau, **row, wall_ms=meta["wall_ms"]))
            spent += row["api_usd"]
        if live:
            print(q["id"], len(records), "decisions; cumulative A + P4 USD", round(spent, 8), flush=True)
    return records


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.parse_args()
    os.umask(0o077)
    freeze(ROOT / "decisions.csv", as_csv(decisions(*escalation_inputs(), live=True)))
