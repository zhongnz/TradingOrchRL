"""One matched four-policy meeting experiment, offline by default.

Native mode requires explicit consent for all four independent per-policy
ledgers. No resume or automatic retry. Preserve partial data on failure.
"""
import argparse
from dataclasses import asdict
from pathlib import Path
import json
import os
from ..budget import atomic_json,money
from ..pilot_run import fingerprint,locked_run
from ..assurance_workbench import PaidTerms
from ..branching import load_development
from ..orchestrator import Mandate
from ..orchestration_acceptance import CASES
from ..workbench import fixture
from .service import execute
from .replay import read,load_single
from .matched import POLICIES,PROTOCOL
from .convergence import METHODS,PRESETS

VERSION="matched_meeting_v1"

def metrics(p,r):
    b=r["budget"] or {};q=r["quality"]
    choices=[x["learned_decision"] for x in r["plans"] if x.get("learned_decision")]
    return dict(policy=p["policy"],status=r["status"],backend=r["backend"],supervisor=r["supervisor"],
                task_count=r["executions"],analysts=sum(t["status"]=="completed" and t["capability"] in ("news","fundamentals") for t in r["tasks"]),
                seconds=r["elapsed_seconds"],api_calls=b.get("attempts",0),accounted_usd=b.get("accounted_usd","0"),
                uncertain_attempts=b.get("uncertain_attempts",0),claims=len(r["registry"]["claims"]),
                quotation_matches=len(q["quotation_matched_claim_ids"]),provenance_inspected=len(q["provenance_checked_claim_ids"]),
                semantic_validation=q["semantic_validation"],completion_gaps=q["completion_gaps"],
                voluntary_stop=any(x["action"]=="stop" and len(x.get("allowed",[]))>1 for x in choices),
                trajectory=[dict(task=t["id"],capability=t["capability"],status=t["status"],depends_on=t["depends_on"]) for t in r["tasks"]],
                decisions=choices)

def collect(root,*,complete=True):
    root=Path(root);plan=read(root/"run_plan.json")
    if plan["kind"]!=VERSION or plan["policies"]!=list(POLICIES):raise ValueError("not a matched meeting plan")
    rows=[];common=None
    for name in POLICIES:
        d=root/name
        if not (d/"summary.json").exists():
            if complete:raise ValueError("missing completed archive "+name)
            break
        p,r=load_single(d)
        if p["policy"]!=name or p["mode"]!=plan["mode"] or p["event_sha256"]!=plan["event_sha256"] or p["mandate"]!=plan["mandate"] or p["model_terms"]!=plan["model_terms"] or p["completion_profile"]!=plan["profile"]:
            raise ValueError("case scope mismatch")
        proto=p.get("matched_protocol")
        if not proto or proto["kind"]!=PROTOCOL:raise ValueError("worker protocol not matched")
        if common is None:common=proto
        if common!=proto:raise ValueError("case protocol mismatch")
        for k in ("alpha","lam","latency_bps_per_second"):
            if proto["spec"][k]!=plan["scenario"][k]:raise ValueError("case scenario mismatch")
        if proto["spec"]["loss_model"]!="severity_mixture":raise ValueError("case loss model mismatch")
        a=None
        if name in ("rl","rsrl"):
            a=read(d/"learned_model.json")
            expected=dict(proto["spec"],lam=0. if name=="rl" else plan["scenario"]["lam"])
            if a["spec"]!=expected or a["provenance"]!=proto["provenance"] or a.get("training_method")!=plan["training_method"] or any(a[k]!=plan[k] for k in ("updates","batch_size","seed")):
                raise ValueError("learned policy settings mismatch")
        rows.append(dict(metrics(p,r),run_sha256=fingerprint(r),plan_sha256=fingerprint(p),
                         artifact_sha256=p.get("learned_artifact_sha256")))
    return dict(kind=VERSION,plan_sha256=fingerprint(plan),mode=plan["mode"],rows=rows,
                complete=len(rows)==len(POLICIES),all_finished_review_required=len(rows)==len(POLICIES) and all(x["status"]=="finished_review_required" for x in rows),
                total_accounted_usd=str(sum((money(x["accounted_usd"]) for x in rows),money(0))),
                total_api_calls=sum(x["api_calls"] for x in rows),total_uncertain_attempts=sum(x["uncertain_attempts"] for x in rows))

def load_suite(root):
    root=Path(root);p=read(root/"run_plan.json");s=read(root/"summary.json")
    actual=collect(root,complete=s["complete"])
    if fingerprint(s)!=fingerprint(actual):raise ValueError("meeting summary fingerprint mismatch")
    return p,s

def run(event,root,*,mode="fixture",terms=None,confirmed=False,allow_assumed=False,transitions=None,
        preset="illustrative_separation",method="imitation_finetune",updates=60,batch_size=128,seed=42):
    if preset not in PRESETS or method not in METHODS or mode not in ("native","fixture"):raise ValueError("invalid meeting settings")
    if mode=="native":
        if confirmed is not True or terms is None or not os.environ.get("OPENAI_API_KEY") or not transitions:
            raise ValueError("native suite requires explicit paid consent, terms, transition archive and local key")
        terms.validate()
    elif terms is not None or confirmed or transitions is not None:
        raise ValueError("fixture suite cannot use paid settings or empirical transitions")
    event.validate(allow_assumed)
    scenario=PRESETS[preset]
    mandate=Mandate(CASES["position_risk"],500,scenario["lam"],max_executions=5,max_decisions=12,
                    deadline_seconds=180,allowed=("fundamentals","news","stress","verify")).validate()
    p=dict(kind=VERSION,mode=mode,event_id=event.event_id,event_sha256=fingerprint(event.to_dict()),
           profile="position_risk",mandate=asdict(mandate),policies=list(POLICIES),
           preset=preset,scenario=scenario,training_method=method,updates=updates,batch_size=batch_size,seed=seed,
           model_terms=asdict(terms) if terms else None,allow_assumed=allow_assumed,
           aggregate_call_cap=4*terms.max_calls if terms else 0,
           aggregate_estimated_usd_cap=str(4*money(terms.budget_usd)) if terms else "0",
           note="Four sequential runs; matched variant-C workers, observable action masks, common synthesis. Native outcomes not financial performance; fixture adaptive is scripted.")
    with locked_run(root,False,p) as path:
        try:
            for policy in POLICIES:
                execute(event,mandate,path/policy,mode=mode,terms=terms,confirmed=confirmed,allow_assumed=allow_assumed,
                        profile="position_risk",policy=policy,matched=True,transitions=transitions,
                        training_method=method if policy in ("rl","rsrl") else "sampled",training_updates=updates,
                        training_batch_size=batch_size,training_seed=seed,loss_model="severity_mixture",
                        risk_alpha=scenario["alpha"],latency_bps_per_second=scenario["latency_bps_per_second"])
                s=collect(path,complete=False);atomic_json(path/"summary.json",s)
                # Stop all future cases if provider usage was unaccounted for or
                # reported above stated token ceiling. No automatic retries.
                if mode=="native":
                    ledger=read(path/policy/"budget.json")
                    if any(a["status"]!="reported" for a in ledger["attempts"]):
                        raise RuntimeError("uncertain/overrun provider usage; suite stopped for review")
                    if money(s["total_accounted_usd"])>money(p["aggregate_estimated_usd_cap"]):
                        raise RuntimeError("aggregate accounted cap exceeded; review")
            return s
        except Exception:
            atomic_json(path/"summary.json",collect(path,complete=False))
            raise

def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("fixture","native"),default="fixture")
    p.add_argument("--output-dir",required=True);p.add_argument("--preset",choices=tuple(PRESETS),default="illustrative_separation")
    p.add_argument("--training-method",choices=METHODS,default="imitation_finetune")
    p.add_argument("--training-updates",type=int,default=60);p.add_argument("--training-batch-size",type=int,default=128)
    p.add_argument("--training-seed",type=int,default=42)
    p.add_argument("--split");p.add_argument("--event-id");p.add_argument("--transitions")
    p.add_argument("--allow-assumed-availability",action="store_true");p.add_argument("--execute-paid",action="store_true")
    p.add_argument("--model",default="gpt-4.1-mini-2025-04-14")
    p.add_argument("--input-token-ceiling",type=int,default=1047576);p.add_argument("--output-token-cap",type=int,default=4000)
    p.add_argument("--input-rate");p.add_argument("--output-rate")
    p.add_argument("--case-calls",type=int,default=24);p.add_argument("--case-budget-usd",default="2")
    a=p.parse_args();terms=None
    if a.mode=="native":
        if not (a.execute_paid and a.split and a.event_id and a.transitions and a.input_rate and a.output_rate):
            p.error("native mode requires explicit paid consent, frozen split/event, transitions and confirmed rates")
        _,events=load_development(a.split,a.allow_assumed_availability)
        event=next((e for e in events if e.event_id==a.event_id),None)
        if event is None:p.error("unknown event")
        terms=PaidTerms(a.model,a.input_token_ceiling,a.output_token_cap,a.input_rate,a.output_rate,a.case_calls,a.case_budget_usd)
        print("Authorised four independent case caps: "+str(4*a.case_calls)+" calls, $"+str(4*money(a.case_budget_usd))+" estimated USD total.")
    else:event=fixture()
    s=run(event,a.output_dir,mode=a.mode,terms=terms,confirmed=a.execute_paid,allow_assumed=a.allow_assumed_availability,
          transitions=a.transitions,preset=a.preset,method=a.training_method,updates=a.training_updates,batch_size=a.training_batch_size,seed=a.training_seed)
    print(json.dumps({k:s[k] for k in ("complete","all_finished_review_required","total_accounted_usd","total_api_calls")},indent=2))
if __name__=="__main__":cli()
