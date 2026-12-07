"""Read-only playback of genuine archived trajectories; never splice paths."""
import json
from pathlib import Path
from ..pilot_run import fingerprint

def read(path):
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)

def load_case(root,case):
    root=Path(root)
    if case not in ("accounting","summary","position_risk"):
        raise ValueError("unknown acceptance case")
    p=read(root/"run_plan.json");s=read(root/"summary.json")
    if p["kind"]!="orchestration_acceptance_v1" or s["plan_sha256"]!=fingerprint(p):
        raise ValueError("acceptance plan fingerprint mismatch")
    case_plan=next(c for c in p["cases"] if c["case_id"]==case)
    metrics=next(c for c in s["results"] if c["case_id"]==case)
    r=read(root/case/"orchestration.json")
    if r["event_id"]!=p["event_id"] or r["event_sha256"]!=p["event_sha256"] or fingerprint(r["mandate"])!=fingerprint(case_plan["mandate"]):
        raise ValueError("case scope mismatch")
    if r["status"]!=metrics["status"] or fingerprint(r["trace"])!=metrics["trace_sha256"]:
        raise ValueError("execution trace fingerprint mismatch")
    if "plans" in r and fingerprint(r["plans"])!=metrics["plan_trace_sha256"]:
        raise ValueError("planning trace fingerprint mismatch")
    tasks={t["id"]:t for t in r["tasks"]}
    for f in (r["final"] or {}).get("task_findings",[]):
        if f["result_sha256"]!=fingerprint(tasks[f["task_id"]]["result"]):
            raise ValueError("final result reference mismatch")
    return p,r,metrics

def load_single(root):
    root=Path(root);p=read(root/"run_plan.json");s=read(root/"summary.json");r=read(root/"orchestration.json")
    if p["kind"]!="demo_single_investigation_v1" or s["plan_sha256"]!=fingerprint(p) or s["result_sha256"]!=fingerprint(r):
        raise ValueError("single-run fingerprint mismatch")
    if p.get("learned_artifact_sha256"):
        artifact=read(root/"learned_model.json")
        if fingerprint(artifact)!=p["learned_artifact_sha256"] or r.get("learned_artifact_sha256")!=p["learned_artifact_sha256"]:
            raise ValueError("learned policy artifact fingerprint mismatch")
    return p,r

def compare_archives(roots,case):
    items=[];common=None
    for root in roots:
        p,r,m=load_case(root,case)
        # Exact comparison only for same case and experimental inputs.
        key=fingerprint({k:p[k] for k in ("event_sha256","financial_sha256","model_terms","case_call_cap","cases","allow_assumed","upstream_commit")})
        if common is None:common=key
        if common!=key:raise ValueError("comparison inputs differ")
        items.append(dict(policy=p.get("policy","action"),status=m["status"],tasks=m["executions"],
                          proposals=m["proposals"],rejected=m["rejected"],api_calls=m["budget"]["case_attempts"],
                          usd=float(m["budget"]["case_accounted_usd"]),seconds=m["elapsed_seconds"],claims=m["distinct_claims"]))
    return items

def steps(r):
    """Order recorded decisions and scheduler rows, not invented timestamps."""
    if "plans" not in r:
        return [dict(kind="action",row=t) for t in r["trace"]]
    out=[]
    for p in r["plans"]:
        # Automatic assurance before next plan is associated with previous plan.
        out.append(dict(kind="plan",row=p))
        out.extend(dict(kind="scheduler",row=t) for t in r["trace"] if t.get("plan_decision")==p["decision"])
    return out
