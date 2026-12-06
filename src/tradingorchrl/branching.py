"""Development-only, budget-controlled native analyst branching experiment."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
from .budget import Budget, atomic_json, money
from .calibration import BRANCHES
from .channels import read
from .dataset import safe_event
from .evidence import timestamp
from .evaluation import normalise_report, review_scores
from .pilot_run import fingerprint, locked_run, read_record, write_record
from .sweep import prepare_output_dir
from .tradingagents_adapter import NativeAnalyst, UPSTREAM_COMMIT

PROTOCOL="development_branching_v1"
SIX_BRANCHES=BRANCHES+(("news","news"),("fundamentals","fundamentals"))

def load_development(path,allow_assumed):
    m=read(Path(path)/"manifest.json")
    if m["kind"]!="sealed_earnings_split_v1" or m["split"]!="development" or not m["label_boundary"]:
        raise ValueError("sealed development split required")
    events=[]
    for entry in m["events"]:
        e=safe_event(Path(path),entry).validate(allow_assumed)
        if entry["split"]!="development" or timestamp(e.as_of)>=timestamp(m["label_boundary"]):
            raise ValueError("non-development event")
        events.append(e)
    if not events or len({e.event_id for e in events})!=len(events):
        raise ValueError("nonempty unique events required")
    return m,events

def select(events,tickers,rank):
    if rank is not None and (type(rank) is not int or rank<1):
        raise ValueError("positive chronological rank required")
    grouped=defaultdict(list)
    for e in events:
        grouped[e.ticker].append(e)
    names=sorted(grouped) if tickers is None else sorted(tickers)
    if not names or len(set(names))!=len(names) or any(len(grouped[t])<(rank or 1) for t in names):
        raise ValueError("missing issuer/rank or duplicate ticker")
    ordered=[sorted(grouped[t],key=lambda e:(timestamp(e.as_of),e.event_id)) for t in names]
    return [e for group in ordered for e in group] if rank is None else [group[rank-1] for group in ordered]

def schedule(events,repetitions,seed,design="four"):
    if type(repetitions) is not int or repetitions<1:
        raise ValueError("positive repetitions required")
    if design not in ("four","six"):
        raise ValueError("unknown branch design")
    rng=random.Random(seed)
    trials=[]
    for e in events:
        for rep in range(repetitions):
            branches=list(SIX_BRANCHES if design=="six" else BRANCHES)
            rng.shuffle(branches)
            for b in branches:
                trials.append(dict(trial_id=f"T{len(trials):04d}",event_id=e.event_id,
                    event_hash=fingerprint(e.to_dict()),repetition=rep,branch=list(b)))
    return trials

def run_trials(events,worker,root,trials,budget=None):
    """Checkpoint each invocation, replay earlier reports, no cross-branch memory."""
    root=Path(root); by_id={e.event_id:e for e in events}
    runs=[]; mechanical=[]
    for trial in trials:
        e=by_id[trial["event_id"]]
        if fingerprint(e.to_dict())!=trial["event_hash"]:
            raise ValueError("trial snapshot changed")
        prior=[]
        for step,role in enumerate(trial["branch"]):
            name=f'{trial["trial_id"]}_step_{step}.json'
            identity=dict(trial=trial,step=step,role=role,prior_hash=fingerprint(prior))
            cp=root/(name+".checkpoint")
            if cp.exists():
                record=read_record(cp,identity)
            else:
                worker.run_key=name
                result=worker.run(role,e,prior,variant="C")
                record=dict(**result,event_id=e.event_id,as_of=e.as_of,step=step,trial_id=trial["trial_id"])
                write_record(cp,identity,record)
            if record["role"]!=role or record["event_id"]!=e.event_id or record["variant"]!="C":
                raise ValueError("worker record mismatch")
            atomic_json(root/name,record)
            runs.append(name)
            mechanical.append(dict(run=name,trial_id=trial["trial_id"],event_id=e.event_id,
                repetition=trial["repetition"],branch=trial["branch"],step=step,role=role,
                metrics=record["metrics"],latency_seconds=record["latency_seconds"],usage=record["usage"]))
            prior.append(dict(role=role,report=record["report"]))
    atomic_json(root/"mechanical_metrics.json",mechanical)
    manifest=dict(kind=PROTOCOL,upstream_commit=UPSTREAM_COMMIT,runs=runs,
        trajectories=len(trials),worker_invocations=len(runs),budget=budget.summary() if budget else None,
        note="Shared SEC sources; C mandate and capability masking fixed. No outcome labels or reference answers passed to worker. Mechanical metrics are not semantic scores.")
    atomic_json(root/"manifest.json",manifest)
    return manifest

def prepare(split,run_dir,inventory_path,out):
    m,events=load_development(split,True)
    by_id={e.event_id:e for e in events}
    root=Path(run_dir); plan=read(root/"run_plan.json"); manifest=read(root/"manifest.json")
    if plan["protocol"]!=PROTOCOL or manifest["kind"]!=PROTOCOL or plan["split_sha256"]!=fingerprint(m):
        raise ValueError("run/split identity mismatch")
    inventory=read(inventory_path)
    if inventory["kind"]!="branch_reference_inventory_v1" or inventory["split"]!="development":
        raise ValueError("development reference inventory required")
    inv={x["event_id"]:x for x in inventory["events"]}
    if len(inv)!=len(inventory["events"]) or set(inv)!=set(by_id):
        raise ValueError("reference inventory must cover sealed development events")
    for eid,e in by_id.items():
        item=inv[eid]; sources={s.source_id:s for s in e.sources}
        if item["event_sha256"]!=fingerprint(e.to_dict()) or not item["facts"] or len({f["id"] for f in item["facts"]})!=len(item["facts"]):
            raise ValueError("reference identity/coverage mismatch")
        for f in item["facts"]:
            s=sources[f["source_id"]]
            if f["source_sha256"]!=s.sha256 or not f["source_excerpt"] or f["source_excerpt"] not in s.text:
                raise ValueError("reference source mismatch")
    keys=[]; blind=[]; names=[]
    for t in plan["trials"]:
        e=by_id[t["event_id"]]
        if t["event_hash"]!=fingerprint(e.to_dict()):
            raise ValueError("trial snapshot changed")
        prior=[]
        for step,role in enumerate(t["branch"]):
            name=f'{t["trial_id"]}_step_{step}.json';names.append(name)
            r=read_record(root/(name+".checkpoint"),dict(trial=t,step=step,role=role,prior_hash=fingerprint(prior)))
            if r!=read(root/name) or r["event_id"]!=e.event_id or r["role"]!=role or r["variant"]!="C":
                raise ValueError("run record changed")
            served=set(r["evidence"]["served_source_ids"])
            sources={s.source_id:s.text for s in e.sources}
            if not served<=set(sources):
                raise ValueError("unknown served source")
            norm=normalise_report(r["report"],sources,served)
            rid="R-"+fingerprint(dict(trial=t,step=step,report=r["report"]))[:20]
            keys.append(dict(review_id=rid,run=name,trial_id=t["trial_id"],event_id=e.event_id,
                branch=t["branch"],repetition=t["repetition"],step=step,role=role))
            blind.append(dict(review_id=rid,event_id=e.event_id,report=r["report"],
                served_source_ids=sorted(served),recovered_claims=norm["claims"],
                prior_reports=prior.copy(),reviewer=None,prose_assertions=[],notes="",
                facts=[dict(fact_id=f["id"],status=None,reviewer=None,observation=None,report_excerpt=None)
                    for f in inv[e.event_id]["facts"]]))
            prior.append(dict(role=role,report=r["report"]))
    if names!=manifest["runs"] or len(set(names))!=len(names) or len({b["review_id"] for b in blind})!=len(blind):
        raise ValueError("complete unique run manifest required")
    blind.sort(key=lambda x:x["review_id"])
    dest=prepare_output_dir(out)
    atomic_json(dest/"review_queue.json",blind)
    atomic_json(dest/"review_key_PRIVATE.json",keys)
    atomic_json(dest/"reference_inventories_PRIVATE.json",inventory)
    atomic_json(dest/"manifest.json",dict(kind=PROTOCOL,run_plan_sha256=fingerprint(plan),
        reference_sha256=fingerprint(inventory),review_queue_sha256=fingerprint(blind),key_sha256=fingerprint(keys),
        reports=len(blind),note="Reviewers see inherited reports to assess propagation; branch labels hidden but not fully blind. Preliminary reference values require human validation."))
    return dict(reports=len(blind),fact_labels=sum(len(r["facts"]) for r in blind))

def score(prepared,reviewed,out):
    root=Path(prepared); m=read(root/"manifest.json")
    inv=read(root/"reference_inventories_PRIVATE.json"); original=read(root/"review_queue.json"); keys=read(root/"review_key_PRIVATE.json")
    if m["kind"]!=PROTOCOL or any(fingerprint(v)!=m[k] for v,k in ((inv,"reference_sha256"),(original,"review_queue_sha256"),(keys,"key_sha256"))):
        raise ValueError("prepared review files changed")
    refs={e["event_id"]:e["facts"] for e in inv["events"]}
    base={r["review_id"]:r for r in original}; reviews=read(reviewed)
    by_id={r["review_id"]:r for r in reviews}
    if len(by_id)!=len(reviews) or set(by_id)!=set(base) or {k["review_id"] for k in keys}!=set(base):
        raise ValueError("complete review set required")
    cumulative=defaultdict(set); cumulative_possible=defaultdict(set); rows=[]
    previous={}; transitions=[]; numeric=[]
    for k in keys:
        rid=k["review_id"]; r=by_id[rid]
        if any(r[field]!=base[rid][field] for field in ("event_id","report","served_source_ids","recovered_claims","prior_reports")):
            raise ValueError("review changed original evidence")
        if not str(r.get("reviewer") or "").strip():
            raise ValueError("report reviewer required")
        metrics=review_scores(refs[k["event_id"]],r["facts"])
        for label in r["facts"]:
            if label["status"] in ("correct","incorrect"):
                excerpt=label.get("report_excerpt")
                if not isinstance(excerpt,str) or not excerpt.strip() or excerpt not in r["report"]:
                    raise ValueError("review requires literal report excerpt")
        correct={f["fact_id"] for f in r["facts"] if f["status"]=="correct"}
        possible=correct|{f["fact_id"] for f in r["facts"] if f["status"]=="indeterminate"}
        tid=k["trial_id"]; prev=cumulative[tid].copy()
        from .branch_review import transition_counts, numerical_audit
        labels={f["fact_id"]:f["status"] for f in r["facts"]}
        numeric.extend(dict(review_id=rid,**x) for x in numerical_audit(refs[k["event_id"]],r))
        if k["step"]==1:
            transitions.append(dict(**k,**transition_counts(previous[tid],labels)))
        previous[tid]=labels
        cumulative[tid].update(correct); cumulative_possible[tid].update(possible)
        n=metrics["inventory_size"]
        rows.append(dict(**k,**metrics,new_correct_facts=len(correct-prev),repeated_correct_facts=len(correct&prev),
            cumulative_coverage_lower=len(cumulative[tid])/n,cumulative_coverage_upper=len(cumulative_possible[tid])/n,
            cumulative_note="Cumulative discovery is ever-correct coverage, not final report consistency or independent verification."))
    grouped=defaultdict(list)
    for r in rows:
        grouped[(tuple(r["branch"]),r["step"])].append(r)
    summary=[dict(branch=list(b),step=s,workers=len(rs),
        mean_coverage_lower=sum(r["coverage_lower"] for r in rs)/len(rs),
        mean_coverage_upper=sum(r["coverage_upper"] for r in rs)/len(rs),
        mean_new_correct_facts=sum(r["new_correct_facts"] for r in rs)/len(rs),
        mean_repeated_correct_facts=sum(r["repeated_correct_facts"] for r in rs)/len(rs),
        mean_cumulative_coverage_lower=sum(r["cumulative_coverage_lower"] for r in rs)/len(rs))
        for (b,s),rs in sorted(grouped.items())]
    dest=prepare_output_dir(out)
    atomic_json(dest/"reviewed_metrics.json",rows);atomic_json(dest/"summary.json",summary)
    from .branch_review import paired_contrasts
    atomic_json(dest/"fact_transitions.json",transitions)
    atomic_json(dest/"numerical_audit.json",numeric)
    atomic_json(dest/"paired_contrasts.json",paired_contrasts(rows))
    return summary

def cli():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="cmd",required=True)
    a=sub.add_parser("run")
    for n in ("split","output-dir","model","budget-usd","input-usd-per-million","output-usd-per-million"):
        a.add_argument("--"+n,required=True)
    a.add_argument("--tickers",nargs="+")
    selection=a.add_mutually_exclusive_group()
    selection.add_argument("--event-rank",type=int,default=2)
    selection.add_argument("--all-events",action="store_true")
    a.add_argument("--design",choices=("four","six"),default="four")
    a.add_argument("--repetitions",type=int,default=1);a.add_argument("--order-seed",type=int,default=42)
    a.add_argument("--max-rounds",type=int,default=2);a.add_argument("--max-calls",type=int,required=True)
    a.add_argument("--input-token-ceiling",type=int,required=True);a.add_argument("--output-token-cap",type=int,default=2500)
    a.add_argument("--allow-assumed-availability",action="store_true");a.add_argument("--resume",action="store_true")
    mode=a.add_mutually_exclusive_group(required=True);mode.add_argument("--dry-run",action="store_true");mode.add_argument("--execute-paid",action="store_true")
    b=sub.add_parser("prepare")
    for n in ("split","runs","inventory","output-dir"): b.add_argument("--"+n,required=True)
    c=sub.add_parser("score")
    for n in ("prepared","reviewed","output-dir"): c.add_argument("--"+n,required=True)
    d=sub.add_parser("assist")
    for n in ("prepared","output-dir"): d.add_argument("--"+n,required=True)
    x=p.parse_args()
    if x.cmd=="assist":
        from .branch_review import assist
        print(json.dumps(assist(x.prepared,x.output_dir),indent=2));return
    if x.cmd=="prepare":
        print(json.dumps(prepare(x.split,x.runs,x.inventory,x.output_dir),indent=2));return
    if x.cmd=="score":
        print(json.dumps(score(x.prepared,x.reviewed,x.output_dir),indent=2));return
    m,all_events=load_development(x.split,x.allow_assumed_availability)
    rank=None if x.all_events else x.event_rank
    events=select(all_events,x.tickers,rank)
    trials=schedule(events,x.repetitions,x.order_seed,x.design)
    workers=sum(len(t["branch"]) for t in trials)
    limit,ir,orr=map(money,(x.budget_usd,x.input_usd_per_million,x.output_usd_per_million))
    if min(limit,ir,orr)<=0 or min(x.max_calls,x.input_token_ceiling,x.output_token_cap)<1 or not 1<=x.max_rounds<=5:
        p.error("positive budget/token/rate limits and 1–5 tool rounds required")
    if any(sum(len(s.text) for s in e.sources)>160000 for e in events):
        p.error("selected event exceeds adapter snapshot limit")
    reservation=(ir*x.input_token_ceiling+orr*x.output_token_cap)/1000000
    plan=dict(protocol=PROTOCOL,split_sha256=fingerprint(m),upstream_commit=UPSTREAM_COMMIT,
        model=x.model,variant="C",event_rank=rank,repetitions=x.repetitions,order_seed=x.order_seed,
        trials=trials,max_rounds=x.max_rounds,input_cap=x.input_token_ceiling,output_cap=x.output_token_cap,
        input_rate=str(ir),output_rate=str(orr),allow_assumed=x.allow_assumed_availability)
    if x.design=="six":
        plan["design"]="six"
    if x.dry_run:
        print(json.dumps(dict(plan=plan,events=len(events),trajectories=len(trials),workers=workers,
            max_model_turns=workers*(x.max_rounds+1),reservation_per_call_usd=str(reservation),
            budget_usd=str(limit),call_limit=x.max_calls,first_call_fits=reservation<=limit),indent=2));return
    if not os.environ.get("OPENAI_API_KEY"):
        p.error("set OPENAI_API_KEY locally")
    from langchain_openai import ChatOpenAI
    llm=ChatOpenAI(model=x.model,base_url="https://api.openai.com/v1",max_retries=0,timeout=90,max_tokens=x.output_token_cap)
    with locked_run(x.output_dir,x.resume,plan) as root:
        budget=Budget(root/"budget.json",max_calls=x.max_calls,limit_usd=limit,
            input_cap=x.input_token_ceiling,output_cap=x.output_token_cap,input_rate=ir,output_rate=orr,require_existing=x.resume)
        worker=NativeAnalyst(llm,x.model,max_rounds=x.max_rounds,allow_assumed=x.allow_assumed_availability,budget=budget)
        print(json.dumps(run_trials(events,worker,root,trials,budget),indent=2))
