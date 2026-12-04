"""Controlled native-worker governance study; separate from F0 and calibration."""
import argparse
from collections import defaultdict
import csv
import json
import os
import random
from pathlib import Path
from .budget import Budget, atomic_json, money
from .calibration import load_events
from .governance import VARIANTS, PROTOCOL
from .pilot_run import locked_run, fingerprint, read_record, write_record
from .tradingagents_adapter import NativeAnalyst, UPSTREAM_COMMIT

def schedule(events,role,repetitions,seed):
    rng=random.Random(seed)
    rows=[]
    for event in events:
        for rep in range(repetitions):
            variants=list(VARIANTS)
            rng.shuffle(variants)
            for variant in variants:
                rows.append(dict(event_id=event.event_id,event_hash=fingerprint(event.to_dict()),
                                 repetition=rep,variant=variant,role=role))
    return rows

def summarize(records):
    groups=defaultdict(list)
    for r in records:
        groups[r["variant"]].append(r)
    def mean(values):
        values=[v for v in values if v is not None]
        return sum(values)/len(values) if values else None
    result=[]
    for variant,rows in sorted(groups.items()):
        result.append(dict(variant=variant,runs=len(rows),
            retrieval_complete_rate=mean([float(r["metrics"]["primary_retrieval_complete"]) for r in rows]),
            mechanically_complete_rate=mean([float(r["metrics"]["investigation_status"]=="retrieval_complete") for r in rows]),
            mean_eligible_coverage=mean([r["metrics"]["eligible_source_coverage"] for r in rows]),
            mean_unavailable_or_blocked_rate=mean([r["metrics"]["unavailable_or_blocked_rate"] for r in rows]),
            mean_claims=mean([r["metrics"]["structured_claims"] for r in rows]),
            mean_matched_claims=mean([r["metrics"]["matched_claims"] for r in rows]),
            mean_latency_seconds=mean([r.get("latency_seconds") for r in rows]),
            mean_model_turns=mean([len(r.get("usage",[])) for r in rows]),
            mean_attempted_model_turns=mean([r.get("attempted_model_turns") for r in rows]),
            mean_blocked_calls=mean([r["metrics"]["blocked_calls"] for r in rows]),
            gate_acceptance_rate=mean([float(r["governance"]["accepted_by_gate"]) for r in rows]) if variant=="D" and all("governance" in r for r in rows) else None,
            mean_accounted_usd=mean([float(r["accounted_usd"]) if r.get("accounted_usd") is not None else None for r in rows]),
            independently_verified_accuracy=None))
    return result

def immutable_json(path,value):
    if path.exists() and json.loads(path.read_text(encoding="utf-8"))!=value:
        raise ValueError(f"{path.name} differs; keep reviewed labels outside generated queues")
    atomic_json(path,value)

def run_trials(events,worker,root,trials,budget=None):
    by_id={e.event_id:e for e in events}
    records=[]
    names=[]
    claim_queue=[]
    prose_queue=[]
    for i,trial in enumerate(trials):
        event=by_id[trial["event_id"]]
        name=f"trial_{i:04d}.json"
        checkpoint=root/(name+".checkpoint")
        if checkpoint.exists():
            record=read_record(checkpoint,trial)
        else:
            worker.run_key=name
            result=worker.run(trial["role"],event,variant=trial["variant"])
            attempts=[a for a in budget.data["attempts"] if a["context"].get("run")==name] if budget else []
            record=dict(**result,event_id=event.event_id,as_of=event.as_of,
                        repetition=trial["repetition"],trial_index=i,
                        accounted_usd=str(sum((money(a["accounted_usd"]) for a in attempts),money(0))) if budget else None,
                        attempted_model_turns=len(attempts) if budget else None)
            write_record(checkpoint,trial,record)
        atomic_json(root/name,record)
        records.append(record)
        names.append(name)
        # Full prose queue even when structured claims are empty. No automatic
        # accuracy score; reviewers should receive a blinded copy.
        prose_queue.append(dict(run=name,event_id=event.event_id,report=record["report"],
            claims=record["claims"],reviewer=None,task_relevance=None,completeness=None,
            unsupported_prose_assertions=None,notes=""))
        for c in record["claims"]:
            claim_queue.append(dict(run=name,event_id=event.event_id,claim_id=c["claim_id"],
                claim=c["claim"],citations=c["citations"],adjudication=None,
                canonical_claim_id=None,materiality_bps=None,adjudicator=None,notes=""))
    immutable_json(root/"label_queue.json",claim_queue)
    immutable_json(root/"prose_review_queue.json",prose_queue)
    summary=summarize(records)
    atomic_json(root/"summary.json",summary)
    with (root/"summary.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    atomic_json(root/"manifest.json",dict(kind="development_governance_comparison",protocol=PROTOCOL,
        runs=names,budget=budget.summary() if budget else None,
        note="Retrieval and parsing metrics are not truth or economic decision quality; repetitions are not independent events."))
    return summary

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--events",required=True)
    p.add_argument("--event",help="ticker or exact event ID; omit for all five")
    p.add_argument("--role",choices=["news","fundamentals"],default="news")
    p.add_argument("--repetitions",type=int,default=5)
    p.add_argument("--order-seed",type=int,default=42)
    p.add_argument("--model",required=True)
    p.add_argument("--output-dir",required=True)
    p.add_argument("--max-rounds",type=int,default=2)
    p.add_argument("--max-calls",type=int,required=True)
    p.add_argument("--budget-usd",required=True)
    p.add_argument("--input-token-ceiling",type=int,required=True)
    p.add_argument("--output-token-cap",type=int,default=2500)
    p.add_argument("--input-usd-per-million",required=True)
    p.add_argument("--output-usd-per-million",required=True)
    p.add_argument("--allow-assumed-availability",action="store_true")
    p.add_argument("--resume",action="store_true")
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run",action="store_true")
    mode.add_argument("--execute-paid",action="store_true")
    a=p.parse_args(argv)
    events=load_events(a.events,a.allow_assumed_availability)
    if a.event:
        events=[e for e in events if a.event in (e.ticker,e.event_id)]
        if len(events)!=1:
            p.error("--event must identify exactly one event")
    if not 1<=a.repetitions<=100 or not 1<=a.max_rounds<=5 or min(a.max_calls,a.input_token_ceiling,a.output_token_cap)<1:
        p.error("invalid experiment limits")
    ir,orr,limit=map(money,(a.input_usd_per_million,a.output_usd_per_million,a.budget_usd))
    if min(ir,orr,limit)<=0:
        p.error("positive prices and budget required")
    trials=schedule(events,a.role,a.repetitions,a.order_seed)
    reserve=(ir*a.input_token_ceiling+orr*a.output_token_cap)/1000000
    turns=len(trials)*(a.max_rounds+1)
    plan=dict(protocol=PROTOCOL,upstream_commit=UPSTREAM_COMMIT,model=a.model,trials=trials,
              order_seed=a.order_seed,max_rounds=a.max_rounds,allow_assumed=a.allow_assumed_availability,
              input_cap=a.input_token_ceiling,output_cap=a.output_token_cap,input_rate=str(ir),output_rate=str(orr))
    if a.dry_run:
        preview=dict(plan=plan,workers=len(trials),max_model_turns=turns,
                     call_limit=a.max_calls,limit_usd=str(limit),
                     reservation_per_call_usd=str(reserve),all_turns_reserved_usd=str(reserve*turns),
                     first_call_fits=reserve<=limit)
        print(json.dumps(preview,indent=2))
        return preview
    if not os.environ.get("OPENAI_API_KEY"):
        p.error("set OPENAI_API_KEY locally")
    from langchain_openai import ChatOpenAI
    llm=ChatOpenAI(model=a.model,base_url="https://api.openai.com/v1",max_retries=0,timeout=90,max_tokens=a.output_token_cap)
    with locked_run(a.output_dir,a.resume,plan) as root:
        budget=Budget(root/"budget.json",max_calls=a.max_calls,limit_usd=limit,input_cap=a.input_token_ceiling,
                      output_cap=a.output_token_cap,input_rate=ir,output_rate=orr,require_existing=a.resume)
        worker=NativeAnalyst(llm,a.model,max_rounds=a.max_rounds,
                             allow_assumed=a.allow_assumed_availability,budget=budget)
        summary=run_trials(events,worker,root,trials,budget)
    print(json.dumps(summary,indent=2))
    return summary

def cli():
    main()

if __name__=="__main__":
    cli()
