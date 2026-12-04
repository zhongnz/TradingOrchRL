"""Descriptive calibration statistics from independently adjudicated claims.

Claim inventory must be exhaustive for the chosen rubric before recall can be
interpreted. No estimates of rare real-world failures or financial payoffs.
"""
from collections import defaultdict
import math

def summarize(runs,labels,inventory):
    # Inventory: event_id -> list of canonical claim IDs established separately.
    if not isinstance(inventory,dict):
        raise ValueError("inventory must map event IDs to lists of claim IDs")
    by_event={}
    for event,ids in inventory.items():
        if not isinstance(ids,list) or not ids or any(not isinstance(i,str) or not i for i in ids) or len(set(ids))!=len(ids):
            raise ValueError("invalid independent inventory")
        by_event[event]=set(ids)
    indexed={}
    for l in labels:
        key=(l["run"],l["claim_id"])
        if key in indexed:
            raise ValueError("duplicate label")
        if l.get("adjudication") not in ("supported","unsupported","contradicted","indeterminate") or not l.get("adjudicator"):
            raise ValueError("every claim needs independent adjudication and reviewer")
        indexed[key]=l
    expected=set()
    groups=defaultdict(list)
    seen=defaultdict(set)
    for name,r in runs.items():
        event=r["event_id"]
        if event not in by_event:
            raise ValueError("missing independent inventory")
        if r["claim_parse_status"]!="parsed":
            raise ValueError("unparsed reports must be manually resolved before calibration")
        branch=tuple(r["branch"])
        key=(event,branch)
        discovered=set()
        counts=defaultdict(int)
        for c in r["claims"]:
            pair=(name,c["claim_id"])
            expected.add(pair)
            l=indexed.get(pair)
            if l is None or l["event_id"]!=event or l["claim"]!=c["claim"]:
                raise ValueError("missing or mismatched claim label")
            status=l["adjudication"]
            counts[status]+=1
            canonical=l.get("canonical_claim_id")
            if status=="supported" and canonical:
                if canonical not in by_event[event]:
                    raise ValueError("supported canonical ID missing from inventory")
                discovered.add(canonical)
        new=discovered-seen[key]
        seen[key].update(discovered)
        usage=r.get("usage",[])
        tokens=sum(u.get("total_tokens",0) for u in usage if isinstance(u,dict)) if usage and all(isinstance(u,dict) and "total_tokens" in u for u in usage) else None
        groups[(r["role"],r["step"])].append(dict(event_id=event,branch=list(branch),
            claims=len(r["claims"]),supported=counts["supported"],unsupported=counts["unsupported"],
            contradicted=counts["contradicted"],indeterminate=counts["indeterminate"],
            discovered=len(discovered),new_discovered=len(new),inventory=len(by_event[event]),
            latency_seconds=r.get("latency_seconds"),tokens=tokens))
    if set(indexed)!=expected:
        raise ValueError("extra labels do not correspond to reports")
    out=[]
    for (role,step),rows in sorted(groups.items()):
        totals={k:sum(r[k] for r in rows) for k in ("claims","supported","unsupported","contradicted","indeterminate","discovered","new_discovered","inventory")}
        decided=totals["supported"]+totals["unsupported"]+totals["contradicted"]
        times=[r["latency_seconds"] for r in rows if r["latency_seconds"] is not None]
        tokens=[r["tokens"] for r in rows if r["tokens"] is not None]
        out.append(dict(role=role,step=step,runs=len(rows),**totals,
            unsupported_or_contradicted_rate=(totals["unsupported"]+totals["contradicted"])/decided if decided else None,
            inventory_coverage=totals["discovered"]/totals["inventory"],
            marginal_inventory_coverage=totals["new_discovered"]/totals["inventory"],
            mean_latency_seconds=math.fsum(times)/len(times) if times else None,
            mean_total_tokens=math.fsum(tokens)/len(tokens) if tokens else None,
            latency_observations=len(times),token_observations=len(tokens),details=rows))
    return dict(kind="descriptive_labelled_development_calibration",groups=out,
        note="Inventory coverage assumes independent exhaustive inventory; groups pool repeated branches, not independent samples. No inferential claims.")
