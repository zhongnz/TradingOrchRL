"""Candidate collection and review-gated chronological dataset sealing.

Collect all Item 2.02 candidates in a predeclared universe. Do not infer
earnings-event identity from the form alone, or silently omit failures.
"""
import argparse
from collections import Counter
from datetime import date
import json
import os
from pathlib import Path
import re
from .budget import atomic_json
from .channels import read
from .edgar import Edgar
from .evidence import Event,timestamp
from .pilot_run import fingerprint
from .sweep import prepare_output_dir

def validate_universe(u):
    if u["kind"]!="development_earnings_universe_v1":
        raise ValueError("unsupported universe")
    start,end=date.fromisoformat(u["start"]),date.fromisoformat(u["end"])
    val,test=timestamp(u["validation_start"]),timestamp(u["test_start"])
    if not start<val.date()<test.date()<=end:
        raise ValueError("invalid chronological splits")
    tickers=[i["ticker"] for i in u["issuers"]]
    ciks=[i["cik"] for i in u["issuers"]]
    if not tickers or len(tickers)!=len(set(tickers)) or len(ciks)!=len(set(ciks)):
        raise ValueError("unique issuer/ticker required")
    if any(not re.fullmatch(r"[A-Z0-9.-]{1,15}",t) for t in tickers) or any(not re.fullmatch(r"\d{1,10}",c) for c in ciks):
        raise ValueError("invalid issuer")
    return u

def partition(as_of,u):
    t=timestamp(as_of)
    return "test" if t>=timestamp(u["test_start"]) else "validation" if t>=timestamp(u["validation_start"]) else "development"

def plan(u,client):
    validate_universe(u)
    candidates=[];failures=[]
    for issuer in u["issuers"]:
        try:
            rows=client.filings(issuer["cik"],u["start"],u["end"])
            if not rows:
                raise ValueError("no Item 2.02 candidates")
            for row in rows:
                acc=row["accessionNumber"]
                if not re.fullmatch(r"\d{10}-\d{2}-\d{6}",acc):
                    raise ValueError("invalid accession")
                timestamp(row["acceptanceDateTime"])
                candidates.append(dict(ticker=issuer["ticker"],cik=issuer["cik"],row=row,
                                       event_id=issuer["ticker"]+"-"+acc))
        except Exception as exc:
            failures.append(dict(ticker=issuer["ticker"],error=str(exc)))
    candidates.sort(key=lambda r:(timestamp(r["row"]["acceptanceDateTime"]),r["event_id"]))
    if len({r["event_id"] for r in candidates})!=len(candidates):
        raise ValueError("duplicate candidate event")
    return dict(kind="earnings_candidate_plan_v1",universe=u,universe_sha256=fingerprint(u),
                candidates=candidates,failures=failures)

def collect(plan_obj,out,client,*,retry_from=None):
    u=validate_universe(plan_obj["universe"])
    if plan_obj["kind"]!="earnings_candidate_plan_v1" or plan_obj["failures"] or fingerprint(u)!=plan_obj["universe_sha256"]:
        raise ValueError("complete validated candidate plan required")
    reused={}
    previous_hash=None
    if retry_from is not None:
        old=Path(retry_from)
        prior=read(old/"manifest.json")
        if prior["kind"]!="earnings_candidate_collection_v1" or prior["plan_sha256"]!=fingerprint(plan_obj) or fingerprint(read(old/"plan.json"))!=fingerprint(plan_obj):
            raise ValueError("retry requires identical frozen plan")
        planned={c["event_id"] for c in plan_obj["candidates"]}
        successful={e["event_id"]:e for e in prior["events"]}
        failed={e["event_id"] for e in prior["failures"]}
        if len(successful)!=len(prior["events"]) or len(failed)!=len(prior["failures"]) or set(successful)&failed or set(successful)|failed!=planned:
            raise ValueError("retry manifest does not account for every candidate")
        for eid,entry in successful.items():
            reused[eid]=safe_event(old,entry)
            if entry["split"]!=partition(reused[eid].as_of,u):
                raise ValueError("retry split mismatch")
        previous_hash=fingerprint(prior)
        if Path(out).resolve()==old.resolve() or old.resolve() in Path(out).resolve().parents:
            raise ValueError("retry must use a new directory outside original")
    root=prepare_output_dir(out)
    (root/"events").mkdir()
    atomic_json(root/"plan.json",plan_obj)
    entries=[];failures=[];queue=[]
    for c in plan_obj["candidates"]:
        try:
            event=reused.get(c["event_id"])
            if event is None:
                event=client.collect(c["ticker"],c["cik"],c["row"]).validate(True)
            if event.event_id!=c["event_id"] or event.ticker!=c["ticker"] or event.cik!=c["cik"]:
                raise ValueError("candidate identity mismatch")
            path="events/"+event.event_id+".json"
            atomic_json(root/path,event.to_dict())
            entries.append(dict(event_id=event.event_id,path=path,sha256=fingerprint(event.to_dict()),
                                as_of=event.as_of,split=partition(event.as_of,u)))
            queue.append(dict(event_id=event.event_id,ticker=event.ticker,as_of=event.as_of,
                include=None,fiscal_period_end=None,reviewer=None,reason=None,source_excerpt=None))
        except Exception as exc:
            failures.append(dict(event_id=c["event_id"],error=str(exc)))
    atomic_json(root/"review_queue.json",queue)
    m=dict(kind="earnings_candidate_collection_v1",plan_sha256=fingerprint(plan_obj),
           events=entries,failures=failures,reused_events=len(reused),retry_manifest_sha256=previous_hash,
           note="Candidate filings only. Review every event before sealing.")
    atomic_json(root/"manifest.json",m)
    return m

def safe_event(root,entry):
    name=entry["event_id"]+".json"
    if not re.fullmatch(r"[A-Z0-9.-]+-\d{10}-\d{2}-\d{6}\.json",name):
        raise ValueError("invalid event ID")
    if entry["path"]!="events/"+name:
        raise ValueError("invalid manifest path")
    e=Event.from_dict(read(root/entry["path"])).validate(True)
    if e.event_id!=entry["event_id"] or fingerprint(e.to_dict())!=entry["sha256"] or e.as_of!=entry["as_of"]:
        raise ValueError("event integrity failure")
    return e

def seal(collection,reviewed,out):
    root=Path(collection);m=read(root/"manifest.json");p=read(root/"plan.json")
    u=validate_universe(p["universe"])
    if m["kind"]!="earnings_candidate_collection_v1" or m["failures"] or p["failures"] or fingerprint(p)!=m["plan_sha256"]:
        raise ValueError("incomplete or changed collection")
    entries={e["event_id"]:e for e in m["events"]}
    if len(entries)!=len(m["events"]) or set(entries)!={c["event_id"] for c in p["candidates"]}:
        raise ValueError("candidate coverage mismatch")
    reviews=read(reviewed)
    by_id={r["event_id"]:r for r in reviews}
    if len(by_id)!=len(reviews) or set(by_id)!=set(entries):
        raise ValueError("one review per candidate required")
    approved=[];excluded=[];periods=set()
    for eid,entry in entries.items():
        e=safe_event(root,entry);r=by_id[eid]
        if type(r.get("include")) is not bool or not str(r.get("reviewer") or "").strip() or not str(r.get("reason") or "").strip():
            raise ValueError("explicit review decision, reviewer and reason required")
        if not r["include"]:
            excluded.append(dict(event_id=eid,reason=r["reason"]))
            continue
        period=date.fromisoformat(r["fiscal_period_end"])
        if period>timestamp(e.as_of).date():
            raise ValueError("future fiscal period")
        excerpt=r.get("source_excerpt")
        if not isinstance(excerpt,str) or not excerpt.strip() or not any(excerpt in s.text for s in e.sources):
            raise ValueError("included event requires literal fiscal-period evidence")
        key=(e.cik,period)
        if key in periods:
            raise ValueError("duplicate issuer fiscal period: resolve in review")
        periods.add(key)
        split=partition(e.as_of,u)
        approved.append((e,dict(**entry,fiscal_period_end=period.isoformat(),reviewer=r["reviewer"])))
        if entry["split"]!=split:
            raise ValueError("split mismatch")
    if not approved:
        raise ValueError("no approved events")
    dest=prepare_output_dir(out)
    for split in ("development","validation","test"):
        (dest/split/"events").mkdir(parents=True)
        subset=[]
        for e,entry in approved:
            if entry["split"]==split:
                atomic_json(dest/split/entry["path"],e.to_dict());subset.append(entry)
        atomic_json(dest/split/"manifest.json",dict(kind="sealed_earnings_split_v1",split=split,events=subset,
                    universe_sha256=fingerprint(u),review_sha256=fingerprint(reviews),
                    label_boundary=u["validation_start"] if split=="development" else u["test_start"] if split=="validation" else None))
    manifest=dict(kind="sealed_earnings_dataset_v1",universe=u,plan_sha256=fingerprint(p),review_sha256=fingerprint(reviews),
        split_counts=dict(Counter(r["split"] for _,r in approved)),excluded=excluded,
        note="Chronological partitions; test outcomes/contents must remain outside model development. Purposive sample.")
    atomic_json(dest/"manifest.json",manifest)
    return manifest

def cli():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest="cmd",required=True)
    a=s.add_parser("plan");a.add_argument("--universe",required=True);a.add_argument("--output-dir",required=True)
    b=s.add_parser("collect");b.add_argument("--plan",required=True);b.add_argument("--output-dir",required=True);b.add_argument("--retry-from",help="reuse verified snapshots from earlier incomplete collection")
    c=s.add_parser("seal");c.add_argument("--collection",required=True);c.add_argument("--reviewed",required=True);c.add_argument("--output-dir",required=True)
    x=p.parse_args()
    if x.cmd=="plan":
        root=prepare_output_dir(x.output_dir)
        result=plan(read(x.universe),Edgar(os.environ.get("SEC_USER_AGENT","")))
        atomic_json(root/"plan.json",result)
        print(json.dumps(dict(candidates=len(result["candidates"]),failures=result["failures"]),indent=2))
        if result["failures"]:
            raise SystemExit("incomplete plan; preserve output and retry in new directory")
    elif x.cmd=="collect":
        result=collect(read(x.plan),x.output_dir,Edgar(os.environ.get("SEC_USER_AGENT","")),retry_from=x.retry_from)
        print(json.dumps(dict(collected=len(result["events"]),reused=result["reused_events"],failures=result["failures"]),indent=2))
        if result["failures"]:
            raise SystemExit("incomplete collection; preserve output")
    else:
        print(json.dumps(seal(x.collection,x.reviewed,x.output_dir),indent=2))
