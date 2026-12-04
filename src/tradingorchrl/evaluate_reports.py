"""Prepare and score blinded offline financial reviews without model calls."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from collections import defaultdict
from .budget import atomic_json
from .sweep import prepare_output_dir
from .evidence import Event
from .pilot_run import fingerprint,read_record
from .evaluation import VERSION,normalise_report,inventory_checks,review_scores,numerical_check

def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def prepare(run_dir,event_path,inventory_path,out,allow_assumed=False):
    run_dir=Path(run_dir)
    event=Event.from_dict(load(event_path)).validate(allow_assumed)
    inventory=load(inventory_path)
    if inventory["event_id"]!=event.event_id:
        raise ValueError("inventory event mismatch")
    ids=[f["id"] for f in inventory["facts"]]
    if not ids or len(ids)!=len(set(ids)):
        raise ValueError("inventory IDs must be unique and nonempty")
    checks=inventory_checks(inventory)
    if any(c["status"]!="pass" for c in checks):
        raise ValueError("reference accounting identity failed")
    plan=load(run_dir/"run_plan.json")
    manifest=load(run_dir/"manifest.json")
    if len(plan["trials"])!=len(manifest["runs"]) or len(set(manifest["runs"]))!=len(manifest["runs"]):
        raise ValueError("complete unique trial manifest required")
    sources={s.source_id:s.text for s in event.sources}
    reports=[]; key=[]; blind=[]
    for i,(name,trial) in enumerate(zip(manifest["runs"],plan["trials"])):
        if name!=f"trial_{i:04d}.json":
            raise ValueError("manifest order/name mismatch")
        if trial["event_id"]!=event.event_id or trial["event_hash"]!=fingerprint(event.to_dict()):
            raise ValueError("trial snapshot mismatch; evaluate one matching event at a time")
        r=read_record(run_dir/(name+".checkpoint"),trial)
        if r!=load(run_dir/name) or r["variant"]!=trial["variant"] or r["event_id"]!=event.event_id:
            raise ValueError("trial record mismatch")
        served=set(r["evidence"]["served_source_ids"])
        if not served<=set(sources):
            raise ValueError("unknown served source")
        norm=normalise_report(r["report"],sources,served)
        blind_id="R-"+fingerprint({"trial":trial,"report":r["report"]})[:16]
        reports.append(dict(run=name,variant=r["variant"],strict_status=r["claim_parse_status"],
                            strict_claims=len(r["claims"]),strict_matched=sum(c["citation_status"]=="matched" for c in r["claims"]),
                            report_sha256=hashlib.sha256(r["report"].encode()).hexdigest(),normalised=norm))
        key.append(dict(review_id=blind_id,run=name,variant=r["variant"],repetition=r["repetition"]))
        blind.append(dict(review_id=blind_id,report=r["report"],served_source_ids=sorted(served),
                          recovered_claims=norm["claims"],reviewer=None,
                          prose_assertions=[],notes="",
                          facts=[dict(fact_id=f["id"],status=None,reviewer=None,observation=None,report_excerpt=None) for f in inventory["facts"]]))
    root=prepare_output_dir(out)
    groups=defaultdict(list)
    for r in reports:
        groups[r["variant"]].append(r)
    summary=[]
    for v,rows in sorted(groups.items()):
        claims=[c for r in rows for c in r["normalised"]["claims"]]
        summary.append(dict(variant=v,runs=len(rows),strict_parsed=sum(r["strict_status"]=="parsed" for r in rows),
             normalised_parsed=sum(r["normalised"]["parse_status"]=="parsed" for r in rows),
             strict_claims=sum(r["strict_claims"] for r in rows),recovered_claims=len(claims),
             strict_matched=sum(r["strict_matched"] for r in rows),
             normalised_contiguous_matched=sum(bool(c["citations"]) and all(q["status"] in ("exact","whitespace_normalised") for q in c["citations"]) for c in claims),
             semantic_accuracy=None))
    atomic_json(root/"normalised_reports.json",reports)
    atomic_json(root/"normalisation_summary.json",summary)
    atomic_json(root/"review_key_PRIVATE.json",key)
    atomic_json(root/"blinded_review_queue.json",sorted(blind,key=lambda r:r["review_id"]))
    atomic_json(root/"reference_inventory.json",inventory)
    atomic_json(root/"manifest.json",dict(protocol=VERSION,run_plan_sha256=fingerprint(plan),inventory_sha256=fingerprint(inventory),
                event_sha256=fingerprint(event.to_dict()),review_key_sha256=fingerprint(key),review_queue_sha256=fingerprint(sorted(blind,key=lambda r:r["review_id"])),accounting_checks=checks,
                note="No semantic accuracy inferred. Independent review required. Keep variant key private."))
    return summary

def score(prepared,reviewed,out):
    root=Path(prepared)
    inventory=load(root/"reference_inventory.json")
    manifest=load(root/"manifest.json")
    if fingerprint(inventory)!=manifest["inventory_sha256"]:
        raise ValueError("reference inventory changed")
    originals=load(root/"blinded_review_queue.json")
    if fingerprint(originals)!=manifest["review_queue_sha256"]:
        raise ValueError("original review queue changed")
    base={r["review_id"]:r for r in originals}
    reviews=load(reviewed)
    by_id={r["review_id"]:r for r in reviews}
    if len(by_id)!=len(reviews) or set(by_id)!=set(base):
        raise ValueError("complete unique review set required")
    key_rows=load(root/"review_key_PRIVATE.json")
    if fingerprint(key_rows)!=manifest["review_key_sha256"]:
        raise ValueError("review key changed")
    key={r["review_id"]:r for r in key_rows}
    if set(key)!=set(base) or len(key)!=len(key_rows):
        raise ValueError("review key mismatch")
    facts={f["id"]:f for f in inventory["facts"]}
    result=[]
    for rid,r in by_id.items():
        if r["report"]!=base[rid]["report"] or r.get("served_source_ids")!=base[rid]["served_source_ids"] or r.get("recovered_claims")!=base[rid]["recovered_claims"]:
            raise ValueError("review modified original evidence")
        metrics=review_scores(inventory["facts"],r["facts"])
        for row in r["facts"]:
            if row["status"] in ("correct","incorrect"):
                excerpt=row.get("report_excerpt")
                if not isinstance(excerpt,str) or not excerpt.strip() or excerpt not in r["report"]:
                    raise ValueError("correct/incorrect review requires a literal report excerpt")
        numerical=[]
        for row in r["facts"]:
            if row.get("observation") is not None:
                numerical.append(dict(fact_id=row["fact_id"],**numerical_check(facts[row["fact_id"]],row["observation"])))
        result.append(dict(**key[rid],**metrics,numerical_checks=numerical))
    groups=defaultdict(list)
    for r in result:
        groups[r["variant"]].append(r)
    summary=[dict(variant=v,runs=len(rows),mean_coverage_lower=sum(r["coverage_lower"] for r in rows)/len(rows),
                  mean_coverage_upper=sum(r["coverage_upper"] for r in rows)/len(rows)) for v,rows in sorted(groups.items())]
    out=prepare_output_dir(out)
    atomic_json(out/"reviewed_metrics.json",result)
    atomic_json(out/"summary.json",summary)
    return summary

def cli():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="cmd",required=True)
    a=sub.add_parser("prepare")
    for name in ("runs","event","inventory","output-dir"):
        a.add_argument("--"+name,required=True)
    a.add_argument("--allow-assumed-availability",action="store_true")
    s=sub.add_parser("score")
    for name in ("prepared","reviewed","output-dir"):
        s.add_argument("--"+name,required=True)
    x=p.parse_args()
    result=prepare(x.runs,x.event,x.inventory,x.output_dir,x.allow_assumed_availability) if x.cmd=="prepare" else score(x.prepared,x.reviewed,x.output_dir)
    print(json.dumps(result,indent=2))
