"""Observable transition export from intact development branches, without review labels."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from .branching import load_development
from .budget import atomic_json
from .channels import read
from .pilot_run import fingerprint,read_record
from .sweep import prepare_output_dir
from .workbench import observable,resource_cost

VERSION="observable_branch_transitions_v1"

def encode(event,records,rates):
    """Runtime-computable proxies, not true coverage, materiality or financial risk."""
    claims=set();quoted=set();served=set();roles=[]
    costs=[];times=[];unparsed=0
    for r in records:
        o=observable(event,r)
        roles.append(r["role"]);served.update(o["served_source_ids"])
        unparsed+=o["recovered_claims"]==0
        for c in o["normalised_claims"]:
            k=" ".join(c["claim"].split())
            claims.add(k)
            if any(q["status"] in ("exact","whitespace_normalised") for q in c["citations"]):
                quoted.add(k)
        costs.append(resource_cost(r,rates));times.append(r["latency_seconds"])
    def total(v):
        return sum(v) if all(x is not None for x in v) else None
    return dict(analyst_count=len(records),news_count=roles.count("news"),fundamentals_count=roles.count("fundamentals"),
        last_role=roles[-1] if roles else None,distinct_text_claims=len(claims),distinct_text_claims_with_matched_quote=len(quoted),
        matched_quote_fraction=len(quoted)/len(claims) if claims else None,
        served_source_count=len(served),reports_without_recovered_claims=unparsed,
        accounted_reported_usd=total(costs),analyst_seconds=total(times),
        source_count=len(event.sources),snapshot_characters=sum(len(s.text) for s in event.sources))

def export(split,runs,out,allow_assumed=False):
    m,events=load_development(split,allow_assumed);by_event={e.event_id:e for e in events}
    root=Path(runs);plan=read(root/"run_plan.json");manifest=read(root/"manifest.json")
    if plan["protocol"]!="development_branching_v1" or manifest["kind"]!=plan["protocol"] or plan["split_sha256"]!=fingerprint(m):
        raise ValueError("archive/split mismatch")
    rates=(plan["input_rate"],plan["output_rate"])
    rows=[];names=[];seen=set()
    for trial in plan["trials"]:
        tid=trial["trial_id"]
        if tid in seen:
            raise ValueError("duplicate trial")
        seen.add(tid)
        e=by_event[trial["event_id"]]
        if fingerprint(e.to_dict())!=trial["event_hash"]:
            raise ValueError("event snapshot mismatch")
        prior=[];records=[]
        for step,role in enumerate(trial["branch"]):
            if role not in ("news","fundamentals"):
                raise ValueError("unsupported role")
            name=f"{tid}_step_{step}.json";names.append(name)
            record=read_record(root/(name+".checkpoint"),dict(trial=trial,step=step,role=role,prior_hash=fingerprint(prior)))
            if record!=read(root/name) or record["event_id"]!=e.event_id or record["role"]!=role or record["variant"]!="C":
                raise ValueError("archive record mismatch")
            before=encode(e,records,rates);records.append(record)
            after=encode(e,records,rates)
            # Only metadata contains issuer/event/branch. Never fit using it as features.
            rows.append(dict(group=dict(event_id=e.event_id,ticker=e.ticker,trial_id=tid,
                repetition=trial["repetition"],step=step,branch=trial["branch"],run=name),
                state=before,action=role,next_state=after,
                observed_resource_cost_usd=resource_cost(record,rates),observed_latency_seconds=record["latency_seconds"],
                recorded_path_end=step+1==len(trial["branch"])))
            prior.append(dict(role=role,report=record["report"]))
    if names!=manifest["runs"] or len(set(names))!=len(names):
        raise ValueError("complete unique archive required")
    result=dict(kind=VERSION,transitions=len(rows),trajectories=len(seen),
        events=len({r["group"]["event_id"] for r in rows}),run_plan_sha256=fingerprint(plan),
        split_sha256=fingerprint(m),transitions_sha256=fingerprint(rows),
        note="Observable proxies only; no private inventory, labels, future returns or rewards. Group by event for validation. Recorded path end is experimental truncation, not an optimal stop label. Independent first reports prevent counterfactual splicing. No fitted transition model.")
    dest=prepare_output_dir(out);atomic_json(dest/"transitions.json",rows);atomic_json(dest/"manifest.json",result)
    return result

def cli():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("split","runs","output-dir"):p.add_argument("--"+n,required=True)
    p.add_argument("--allow-assumed-availability",action="store_true")
    a=p.parse_args();print(json.dumps(export(a.split,a.runs,a.output_dir,a.allow_assumed_availability),indent=2))
