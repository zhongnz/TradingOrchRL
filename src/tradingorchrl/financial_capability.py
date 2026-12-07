"""Runtime financial calculations from explicitly authorised source-row maps.

No reference inventory, adjudication labels, market outcomes or live requests.
Maps are human/AI-assisted layout annotations and must be separately reviewed.
"""
from copy import deepcopy
from decimal import Decimal
from pathlib import Path
from .channels import read
from .financial_extraction import extract
from .pilot_run import fingerprint

def calculate(event,entry,mapping):
    # Accept only layout specifications, never a precomputed reference answer.
    if set(mapping)!={"event_id","event_sha256","reviewer","metrics"}:
        raise ValueError("expected source-layout mapping only")
    fields={"metric_id","source_id","scope","unit","column_order","section_start",
        "section_end","period_unit_header","row_label","periods","xbrl_concepts","value_columns"}
    if any(not isinstance(s,dict) or set(s)-fields for s in mapping["metrics"]):
        raise ValueError("unexpected mapping fields")
    rows=extract(event,entry,mapping)
    calculations=[]
    for r in rows:
        if r["status"]!="available":
            continue
        cur,prior=Decimal(r["current"]),Decimal(r["prior"])
        calculations.append(dict(metric_id=r["metric_id"],unit=r["unit"],periods=r["periods"],
            absolute_change=str(cur-prior),percentage_change=str((cur/prior-1)*100) if prior>0 else None,
            source_id=r["source_id"],source_excerpt=r["source_excerpt"]))
    return dict(status="available" if calculations else "unavailable",mapping_sha256=fingerprint(mapping),
        rows=rows,calculations=calculations,
        note="Deterministic arithmetic from annotated frozen primary rows. Mapping semantics and comparability require review; no XBRL reconciliation or market data implied.")

def load_financial(event,split,mappings):
    manifest=read(Path(split)/"manifest.json")
    entries=[x for x in manifest["events"] if x["event_id"]==event.event_id]
    maps=[x for x in read(mappings) if x["event_id"]==event.event_id]
    if manifest["kind"]!="sealed_earnings_split_v1" or manifest["split"]!="development" or len(entries)!=1 or len(maps)!=1:
        raise ValueError("unique sealed development event and layout map required")
    # The caller loaded and validated this event through load_development.
    result=calculate(event,entries[0],maps[0])
    return deepcopy(result)
