"""Reviewed row-mapping extraction for arbitrary issuer exhibit layouts.

Maps are development annotations, not automatically inferred ground truth.
No reference numerical values or outcomes are inputs. Literal source anchors
locate a two-column financial row. Reject conflicts and unsupported layouts.
"""
import argparse
from datetime import date
from decimal import Decimal,InvalidOperation
import json
import os
from pathlib import Path
import re
from .budget import atomic_json
from .channels import read
from .dataset import safe_event
from .edgar import Edgar
from .evidence import timestamp
from .evaluation import decimal
from .pilot_run import fingerprint
from .sweep import prepare_output_dir
from .xbrl import filing_metadata,select_fact

NUM=r"(?:\((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\)|-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
UNITS={"USD":Decimal(1),"USD_thousand":Decimal(1000),"USD_million":Decimal(1000000),"USD_per_share":Decimal(1)}

def parse_number(v):
    return decimal(v.replace(",","").replace("(","-").replace(")",""))

def extract(event,entry,mapping):
    if mapping["event_id"]!=event.event_id or mapping["event_sha256"]!=fingerprint(event.to_dict()):
        raise ValueError("mapping event/hash mismatch")
    if not str(mapping.get("reviewer") or "").strip():
        raise ValueError("mapping reviewer required")
    by_source={s.source_id:s for s in event.sources}
    results=[];seen=set()
    for spec in mapping["metrics"]:
        key=spec["metric_id"]
        if not re.fullmatch(r"[a-z][a-z0-9_]*",key) or key in seen:
            raise ValueError("unique metric ID required")
        seen.add(key)
        if spec["unit"] not in UNITS or spec["scope"]!="consolidated":
            raise ValueError("unsupported units or accounting scope")
        if spec["column_order"] not in ("current_prior","prior_current"):
            raise ValueError("explicit column order required")
        columns=spec.get("value_columns",[0,1])
        if not isinstance(columns,list) or len(columns)!=2 or any(type(i) is not int or not 0<=i<=5 for i in columns) or columns[0]>=columns[1]:
            raise ValueError("two increasing zero-based numeric column indices required")
        periods=spec["periods"]
        if set(periods)!={"current","prior"}:
            raise ValueError("explicit current/prior periods required")
        for period in periods.values():
            end=date.fromisoformat(period["end"])
            start=date.fromisoformat(period["start"]) if period["start"] is not None else None
            if end>timestamp(event.as_of).date() or (start and start>end):
                raise ValueError("invalid period")
        if periods["current"]["end"]!=entry["fiscal_period_end"] or periods["prior"]["end"]>=periods["current"]["end"]:
            raise ValueError("current/prior period mismatch")
        if (periods["prior"]["start"] is None)!=(periods["current"]["start"] is None):
            raise ValueError("inconsistent duration/instant period")
        concepts=spec.get("xbrl_concepts",[])
        if not isinstance(concepts,list) or any(not isinstance(c,str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*",c) for c in concepts) or len(set(concepts))!=len(concepts):
            raise ValueError("invalid XBRL concept map")
        source=by_source.get(spec["source_id"])
        if source is None:
            raise ValueError("source not in frozen event")
        text=source.text
        start,end,header,label=(spec[k] for k in ("section_start","section_end","period_unit_header","row_label"))
        if any(not isinstance(x,str) or not x.strip() for x in (start,header,label)):
            raise ValueError("literal anchors required")
        if text.count(start)!=1:
            results.append(dict(metric_id=key,status="unavailable",reason="ambiguous_section"));continue
        body=text.split(start,1)[1]
        if end is not None:
            if not isinstance(end,str) or not end.strip() or body.count(end)!=1:
                results.append(dict(metric_id=key,status="unavailable",reason="ambiguous_section_end"));continue
            body=body.split(end,1)[0]
        if body.count(header)!=1:
            results.append(dict(metric_id=key,status="unavailable",reason="missing_period_unit_header"));continue
        body=body.split(header,1)[1]
        pattern=r"(?<![\w])"+re.escape(label)+(r"\s+\$?\s*("+NUM+r")(?![\d,.])")*(columns[-1]+1)
        matches=list(re.finditer(pattern,body))
        if len(matches)!=1:
            results.append(dict(metric_id=key,status="unavailable",reason="missing_or_ambiguous_row"));continue
        m=matches[0]
        v=[parse_number(m[i+1]) for i in columns]
        if spec["column_order"]=="prior_current":
            v.reverse()
        current,prior=v
        # Explicit concept mapping is optional. A reviewer must establish
        # semantic equivalence; never infer bank revenue/segments by name.
        results.append(dict(metric_id=key,status="available",source_id=source.source_id,
            source_sha256=source.sha256,source_excerpt=m[0],scope=spec["scope"],unit=spec["unit"],
            periods=periods,current=str(current),prior=str(prior),
            relative_change=str(current/prior-1) if prior>0 else None,xbrl_concepts=concepts))
    return results

def requests(rows):
    out=[]
    for row in rows:
        if row["status"]!="available" or not row["xbrl_concepts"]:
            continue
        for name in ("current","prior"):
            period=row["periods"][name]
            out.append(dict(fact_id=row["metric_id"]+"_"+name,concepts=row["xbrl_concepts"],
                            unit="USD/shares" if row["unit"]=="USD_per_share" else "USD",
                            start=period["start"],end=period["end"]))
    return out

def requests_from_mapping(mapping):
    """Predeclared requests do not depend on whether primary extraction succeeded."""
    rows=[dict(metric_id=s["metric_id"],status="available",unit=s["unit"],periods=s["periods"],
               xbrl_concepts=s.get("xbrl_concepts",[])) for s in mapping["metrics"]]
    return requests(rows)

def reconcile_rows(rows,selected):
    by_id={r["metric_id"]+"_"+p:(r,p) for r in rows if r["status"]=="available" for p in ("current","prior")}
    out=[]
    for s in selected:
        if s["fact_id"] not in by_id:
            out.append(dict(fact_id=s["fact_id"],status="primary_unavailable"));continue
        row,p=by_id[s["fact_id"]]
        result=dict(fact_id=s["fact_id"],status=s["status"])
        if s["status"]=="available":
            structured=decimal(s["selected"]["value"])/UNITS[row["unit"]]
            primary=decimal(row[p])
            # Rounding is based on displayed decimal precision in the row.
            increment=Decimal(1).scaleb(primary.as_tuple().exponent)
            result.update(primary_value=str(primary),structured_value=str(structured),unit=row["unit"],
                status="within_rounding" if abs(primary-structured)<=increment/2 else "discrepancy")
        out.append(result)
    return out

def build(split_dir,mappings_path,out,client=None):
    root=Path(split_dir);m=read(root/"manifest.json")
    if m["kind"]!="sealed_earnings_split_v1":
        raise ValueError("sealed split required")
    maps=read(mappings_path)
    by_id={x["event_id"]:x for x in maps}
    if len(by_id)!=len(maps) or set(by_id)!={e["event_id"] for e in m["events"]}:
        raise ValueError("one explicit mapping per event required; empty metrics allowed")
    dest=prepare_output_dir(out)
    (dest/"public").mkdir();(dest/"private").mkdir()
    primary=[];structured=[];private=[];failures=[];cache={}
    for entry in m["events"]:
        e=safe_event(root,entry)
        rows=extract(e,entry,by_id[e.event_id])
        primary.append(dict(event_id=e.event_id,event_sha256=entry["sha256"],facts=rows))
        if client is None:
            continue
        try:
            req=requests_from_mapping(by_id[e.event_id])
            if not req:
                selected=[]
            else:
                if e.cik not in cache:
                    url=f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(e.cik):010d}.json"
                    raw=client.fetch(url);facts=json.loads(raw)
                    if int(facts["cik"])!=int(e.cik):
                        raise ValueError("CIK mismatch")
                    (dest/"private"/f"CIK{int(e.cik):010d}_companyfacts_RAW.json").write_bytes(raw)
                    cache[e.cik]=facts
                metadata=filing_metadata(client,e.cik,min(r["start"] or r["end"] for r in req),e.as_of[:10])
                selected=[select_fact(cache[e.cik],metadata,r,e.as_of,allow_assumed=True) for r in req]
                atomic_json(dest/"private"/(e.event_id+"_filings.json"),metadata)
            structured.append(dict(event_id=e.event_id,event_sha256=entry["sha256"],as_of=e.as_of,
                channel="xbrl",availability_basis="assumed_lag_24h",
                source_url=f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(e.cik):010d}.json",facts=selected))
            private.append(dict(event_id=e.event_id,checks=reconcile_rows(rows,selected)))
        except Exception as exc:
            failures.append(dict(event_id=e.event_id,error=str(exc)))
    atomic_json(dest/"public"/"primary_features.json",dict(kind="reviewed_mapping_features_v1",split=m["split"],events=primary,
        note="Reviewed extraction mappings, not native agent outputs. Do not give unacquired primary features to policy."))
    atomic_json(dest/"public"/"xbrl_features.json",dict(kind="filtered_xbrl_features_v1",split=m["split"],events=structured,
        note="Do not give unacquired structured evidence to policy; request schema predeclared by reviewer."))
    atomic_json(dest/"private"/"reconciliation_PRIVATE.json",private)
    result=dict(kind="financial_extraction_manifest_v1",split_sha256=fingerprint(m),mappings_sha256=fingerprint(maps),
        events=len(primary),mapped_metrics=sum(len(x["facts"]) for x in primary),
        extracted_metrics=sum(f["status"]=="available" for x in primary for f in x["facts"]),
        xbrl_events=len(structured),failures=failures)
    atomic_json(dest/"manifest.json",result)
    return result

def cli():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("split","mappings","output-dir"):
        p.add_argument("--"+n,required=True)
    p.add_argument("--collect-xbrl",action="store_true")
    p.add_argument("--allow-assumed-availability",action="store_true")
    a=p.parse_args()
    if not a.allow_assumed_availability:
        p.error("explicit historical availability assumption required")
    result=build(a.split,a.mappings,a.output_dir,Edgar(os.environ.get("SEC_USER_AGENT","")) if a.collect_xbrl else None)
    print(json.dumps(result,indent=2))
    if result["failures"]:
        raise SystemExit("incomplete XBRL collection; preserve outputs")
