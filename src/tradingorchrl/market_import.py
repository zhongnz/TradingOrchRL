"""Create a development market-export specification and validate licensed bars.

Provider-neutral input: no download, no adjustment inference, no imputation.
Availability is explicitly assumed from completed session plus stated lag.
"""
import argparse
from bisect import bisect_right
import csv
from datetime import timedelta
import json
import math
from pathlib import Path
from .branching import load_development
from .market_outcomes import load_calendar, csv_rows, load_bars, sha
from .pilot_run import fingerprint
from .budget import atomic_json
from .evidence import timestamp
from .sweep import prepare_output_dir

FIELDS=("ticker","session","open","close","volume","corporate_action")

def requirements(split,calendar_path):
    m,events=load_development(split,True)
    calendar=load_calendar(calendar_path)
    boundary=timestamp(m["label_boundary"])
    opens=[s["open_at"] for s in calendar]
    needed=set(); incomplete=[]
    for e in events:
        cutoff=timestamp(e.as_of)
        if not opens[0]<=cutoff<calendar[-1]["close_at"]:
            raise ValueError("event outside calendar")
        prior=[s for s in calendar if s["close_at"]<=cutoff][-21:]
        if len(prior)!=21:
            incomplete.append(dict(event_id=e.event_id,reason="lookback_incomplete"))
        needed.update((e.ticker,s["session"]) for s in prior)
        for delay in (0,30,60):
            j=bisect_right(opens,cutoff+timedelta(minutes=delay))
            for h in (1,5,20):
                window=calendar[j:j+h]
                if len(window)!=h:
                    incomplete.append(dict(event_id=e.event_id,delay_minutes=delay,horizon=h,reason="calendar_horizon_incomplete"))
                    continue
                if window[-1]["close_at"]<boundary:
                    needed.update((e.ticker,s["session"]) for s in window)
    if incomplete:
        raise ValueError("calendar missing required sessions: "+str(incomplete))
    return m,calendar,needed

def write_csv(path,fields,rows):
    with Path(path).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def export_requirements(split,calendar_path,out):
    m,calendar,needed=requirements(split,calendar_path)
    dest=prepare_output_dir(out)
    write_csv(dest/"required_sessions.csv",("ticker","session"),[dict(ticker=t,session=s) for t,s in sorted(needed)])
    result=dict(kind="development_market_requirements_v1",split_sha256=fingerprint(m),
        calendar_sha256=sha(calendar_path),required_pairs=len(needed),tickers=sorted({t for t,s in needed}),
        start=min(s for t,s in needed),end=max(s for t,s in needed),input_fields=list(FIELDS),
        note="Authorised provider export only; raw unadjusted prices, volume and explicit corporate-action status. Development windows only; not market observations.")
    atomic_json(dest/"manifest.json",result);return result

def import_bars(split,calendar_path,raw,out,*,provider,archive_id,lag_minutes,allow_assumed):
    if not allow_assumed or not all(str(x).strip() for x in (provider,archive_id)) or type(lag_minutes) is not int or lag_minutes<0:
        raise ValueError("provider/archive provenance and nonnegative explicit assumed availability lag required")
    m,calendar,needed=requirements(split,calendar_path)
    sessions={s["session"]:s for s in calendar}
    selected={};seen=set();ignored=0
    for row in csv_rows(raw,FIELDS):
        key=(row["ticker"],row["session"])
        if key in seen:
            raise ValueError("duplicate provider bar")
        seen.add(key)
        if key not in needed:
            ignored+=1;continue
        if row["corporate_action"] not in ("none","split","dividend","other","unknown"):
            raise ValueError("explicit corporate action status required; missing is not none")
        op,cl=float(row["open"]),float(row["close"]);volume=int(row["volume"])
        if not all(math.isfinite(x) and x>0 for x in (op,cl)) or volume<0:
            raise ValueError("invalid provider bar")
        selected[key]=dict(**row,available_at=(sessions[key[1]]["close_at"]+timedelta(minutes=lag_minutes)).isoformat())
    missing=needed-set(selected)
    dest=prepare_output_dir(out)
    path=dest/"bars.csv"
    write_csv(path,("ticker","session","open","close","volume","available_at","corporate_action"),[selected[k] for k in sorted(selected)])
    load_bars(path,calendar)
    write_csv(dest/"missing_sessions.csv",("ticker","session"),[dict(ticker=t,session=s) for t,s in sorted(missing)])
    actions={a:sum(r["corporate_action"]==a for r in selected.values()) for a in ("none","split","dividend","other","unknown")}
    result=dict(kind="development_market_import_v1",split_sha256=fingerprint(m),calendar_sha256=sha(calendar_path),
        provider=provider,archive_id=archive_id,raw_sha256=sha(raw),bars_sha256=sha(path),required_pairs=len(needed),
        imported_pairs=len(selected),missing_pairs=len(missing),ignored_pairs=ignored,corporate_action_counts=actions,
        assumed_availability_lag_minutes=lag_minutes,
        note="Assumed availability, not archival proof. User must verify provider price basis and corporate-action history. Missing rows not filled. Keep bars and outcomes evaluator-only.")
    atomic_json(dest/"manifest.json",result);return result

def cli():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="cmd",required=True)
    for cmd in ("requirements","import"):
        a=sub.add_parser(cmd)
        for n in ("split","calendar","output-dir"):
            a.add_argument("--"+n,required=True)
        if cmd=="import":
            for n in ("raw","provider","archive-id"):
                a.add_argument("--"+n,required=True)
            a.add_argument("--lag-minutes",type=int,required=True)
            a.add_argument("--allow-assumed-availability",action="store_true")
    x=p.parse_args()
    if x.cmd=="requirements":
        result=export_requirements(x.split,x.calendar,x.output_dir)
    else:
        result=import_bars(x.split,x.calendar,x.raw,x.output_dir,provider=x.provider,
            archive_id=x.archive_id,lag_minutes=x.lag_minutes,allow_assumed=x.allow_assumed_availability)
    print(json.dumps(result,indent=2))
