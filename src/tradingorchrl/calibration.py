"""Five-event collection, frozen native analyst branches, and manual label export."""
import argparse
import json
import os
from pathlib import Path
from .edgar import Edgar
from .evidence import Event, stress_loss_bps
from .sweep import prepare_output_dir
from .tradingagents_adapter import NativeAnalyst, UPSTREAM_COMMIT
from .budget import Budget, atomic_json
from .pilot_run import locked_run, fingerprint, read_record, write_record

# Preselected issuers, not cherry-picked realised returns.
ISSUERS=(("AAPL","320193"),("MSFT","789019"),("NVDA","1045810"),("AMZN","1018724"),("GOOGL","1652044"))
BRANCHES=(("news",),("fundamentals",),("news","fundamentals"),("fundamentals","news"))

def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")

def collect(out,start,end,user_agent):
    root=prepare_output_dir(out)
    client=Edgar(user_agent)
    events=[]
    failures=[]
    for ticker,cik in ISSUERS:
        try:
            rows=client.filings(cik,start,end)
            if not rows:
                raise ValueError("no item 2.02 8-K in specified window")
            event=client.collect(ticker,cik,rows[0])
            write(root/f"{ticker}.json",event.to_dict())
            events.append(f"{ticker}.json")
        except Exception as exc:
            failures.append(dict(ticker=ticker,error=str(exc)))
    write(root/"manifest.json",dict(kind="provisional_sec_pilot",selection="first Item 2.02 8-K per preselected issuer in inclusive filing-date window",
         start=start,end=end,events=events,failures=failures,
         note="Acceptance plus 24 hours is an assumed availability cutoff, not verified publication. No market or social snapshots. No labels."))
    if failures:
        raise RuntimeError("collection incomplete; inspect manifest; preserve partial outputs")
    return events

def load_events(path,allow_assumed):
    root=Path(path)
    manifest=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    if manifest["failures"] or len(manifest["events"])!=5:
        raise ValueError("complete five-event pilot required")
    events=[]
    for name in manifest["events"]:
        if Path(name).name!=name:
            raise ValueError("invalid manifest entry")
        events.append(Event.from_dict(json.loads((root/name).read_text(encoding="utf-8"))).validate(allow_assumed))
    if len({e.event_id for e in events})!=5:
        raise ValueError("duplicate event")
    return events

def run_branches(events,worker,out,*,branches=BRANCHES,managed=False,budget=None):
    root=Path(out) if managed else prepare_output_dir(out)
    runs=[]
    labels=[]
    for i,event in enumerate(events):
        for j,branch in enumerate(branches):
            prior=[]
            for k,role in enumerate(branch):
                name=f"event_{i}_branch_{j}_step_{k}.json"
                identity=dict(event_hash=fingerprint(event.to_dict()),branch=list(branch),step=k,
                              role=role,prior_hash=fingerprint(prior))
                checkpoint=root/(name+".checkpoint")
                if managed and checkpoint.exists():
                    record=read_record(checkpoint,identity)
                else:
                    if managed:
                        worker.run_key=name
                    result=worker.run(role,event,prior)
                    record=dict(event_id=event.event_id,as_of=event.as_of,branch=list(branch),
                                step=k,**result)
                    if managed:
                        write_record(checkpoint,identity,record)
                atomic_json(root/name,record)
                runs.append(name)
                prior.append(dict(role=role,report=record["report"]))
                for claim in record["claims"]:
                    labels.append(dict(run=name,event_id=event.event_id,claim_id=claim["claim_id"],
                        claim=claim["claim"],citations=claim["citations"],
                        adjudication=None,canonical_claim_id=None,materiality_bps=None,
                        adjudicator=None,notes=""))
    # Never overwrite reviewed labels; the generated queue is immutable after completion.
    queue=root/"label_queue.json"
    if queue.exists() and json.loads(queue.read_text(encoding="utf-8"))!=labels:
        raise ValueError("existing label queue differs; preserve reviewed labels separately")
    atomic_json(queue,labels)
    atomic_json(root/"manifest.json",dict(kind="development_worker_calibration_unlabelled",
        upstream_commit=UPSTREAM_COMMIT,runs=runs,events=[e.event_id for e in events],
        branches=branches,budget=budget.summary() if budget else None,hypothetical_stress_loss_bps={e.event_id:stress_loss_bps(e.exposure_bps,.20) for e in events},
        note="Claims require independent adjudication; quotation matching is not truth. No estimated recall, error rates or calibration until labelled."))
    return runs

def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="cmd",required=True)
    c=sub.add_parser("collect")
    c.add_argument("--start",default="2025-01-01")
    c.add_argument("--end",default="2025-06-30")
    c.add_argument("--output-dir",required=True)
    r=sub.add_parser("run")
    r.add_argument("--events",required=True)
    r.add_argument("--output-dir",required=True)
    r.add_argument("--model",required=True)
    r.add_argument("--allow-assumed-availability",action="store_true")
    r.add_argument("--execute-paid",action="store_true")
    r.add_argument("--max-rounds",type=int,default=2)
    r.add_argument("--event",help="select one ticker or exact event ID")
    r.add_argument("--branch",choices=["news","fundamentals","news-fundamentals","fundamentals-news"])
    r.add_argument("--resume",action="store_true")
    r.add_argument("--dry-run",action="store_true",help="print scope and reservation estimate without provider calls or writes")
    r.add_argument("--max-calls",type=int,required=True)
    r.add_argument("--budget-usd",required=True)
    r.add_argument("--input-token-ceiling",type=int,required=True,help="full model billed context upper bound")
    r.add_argument("--output-token-cap",type=int,default=2500)
    r.add_argument("--input-usd-per-million",required=True)
    r.add_argument("--output-usd-per-million",required=True)
    s=sub.add_parser("summarize")
    s.add_argument("--runs",required=True)
    s.add_argument("--labels",required=True)
    s.add_argument("--inventory",required=True)
    s.add_argument("--output",required=True)
    a=parser.parse_args()
    if a.cmd=="collect":
        from datetime import date
        if date.fromisoformat(a.start)>date.fromisoformat(a.end):
            parser.error("invalid date window")
        collect(a.output_dir,a.start,a.end,os.environ.get("SEC_USER_AGENT",""))
    elif a.cmd=="summarize":
        from .worker_statistics import summarize
        root=Path(a.runs)
        manifest=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
        runs={}
        for name in manifest["runs"]:
            if Path(name).name!=name:
                raise ValueError("invalid run filename")
            runs[name]=json.loads((root/name).read_text(encoding="utf-8"))
        labels=json.loads(Path(a.labels).read_text(encoding="utf-8"))
        inventory=json.loads(Path(a.inventory).read_text(encoding="utf-8"))
        output=Path(a.output)
        if output.exists():
            parser.error("choose a new summary filename")
        output.parent.mkdir(parents=True,exist_ok=True)
        write(output,summarize(runs,labels,inventory))
    else:
        from .budget import money
        events=load_events(a.events,a.allow_assumed_availability)
        if a.event:
            events=[e for e in events if a.event in (e.ticker,e.event_id)]
            if len(events)!=1:
                parser.error("--event must identify exactly one event")
        branches=(tuple(a.branch.split("-")),) if a.branch else BRANCHES
        workers=len(events)*sum(map(len,branches))
        input_rate,output_rate=money(a.input_usd_per_million),money(a.output_usd_per_million)
        limit=money(a.budget_usd)
        if not 1<=a.max_rounds<=5 or min(a.max_calls,a.input_token_ceiling,a.output_token_cap)<1 or min(input_rate,output_rate,limit)<=0:
            parser.error("positive limits and rates required")
        reservation=(input_rate*a.input_token_ceiling+output_rate*a.output_token_cap)/1000000
        plan=dict(version=2,upstream_commit=UPSTREAM_COMMIT,model=a.model,
                  events=[dict(event_id=e.event_id,sha256=fingerprint(e.to_dict())) for e in events],
                  branches=[list(b) for b in branches],max_rounds=a.max_rounds,
                  output_token_cap=a.output_token_cap,allow_assumed=a.allow_assumed_availability,
                  input_token_ceiling=a.input_token_ceiling,input_rate=str(input_rate),output_rate=str(output_rate))
        if a.dry_run:
            print(json.dumps(dict(plan=plan,workers=workers,max_model_turns=workers*(a.max_rounds+1),
                reservation_per_call_usd=str(reservation),call_limit=a.max_calls,budget_usd=str(limit),
                first_call_fits=reservation<=limit),indent=2))
            return
        if not a.execute_paid:
            parser.error("explicit --execute-paid required")
        if not os.environ.get("OPENAI_API_KEY"):
            parser.error("set OPENAI_API_KEY locally")
        from langchain_openai import ChatOpenAI
        # Do not allow an environment-supplied alternate OpenAI endpoint.
        llm=ChatOpenAI(model=a.model,base_url="https://api.openai.com/v1",
                       max_retries=0,timeout=90,max_tokens=a.output_token_cap)
        with locked_run(a.output_dir,a.resume,plan) as root:
            budget=Budget(root/"budget.json",max_calls=a.max_calls,limit_usd=limit,
                          input_cap=a.input_token_ceiling,output_cap=a.output_token_cap,
                          input_rate=input_rate,output_rate=output_rate,require_existing=a.resume)
            worker=NativeAnalyst(llm,a.model,max_rounds=a.max_rounds,
                                 allow_assumed=a.allow_assumed_availability,budget=budget)
            run_branches(events,worker,root,branches=branches,managed=True,budget=budget)
