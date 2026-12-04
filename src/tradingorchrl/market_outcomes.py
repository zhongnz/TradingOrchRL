"""Strict session-based market label pipeline, separate from policy features.

Historical price observations from a user-supplied licensed archive.
No fabricated data; no close known before its availability; no silently
skipped missing sessions or corporate actions.
"""
import argparse
from bisect import bisect_right
import csv
from datetime import date,timedelta
import hashlib
import json
import math
from pathlib import Path
from statistics import stdev
from .budget import atomic_json
from .channels import read
from .dataset import safe_event
from .evidence import timestamp
from .pilot_run import fingerprint
from .sweep import prepare_output_dir

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def csv_rows(path,fields):
    with open(path,newline="",encoding="utf-8-sig") as f:
        reader=csv.DictReader(f)
        if set(reader.fieldnames or [])!=set(fields) or len(reader.fieldnames or [])!=len(fields):
            raise ValueError("incorrect CSV schema: "+str(fields))
        for r in reader:
            if None in r or any(v is None for v in r.values()):
                raise ValueError("malformed CSV row")
            yield r

def load_calendar(path):
    rows=[]
    for r in csv_rows(path,("session","open_at","close_at")):
        day=date.fromisoformat(r["session"])
        op,cl=timestamp(r["open_at"]),timestamp(r["close_at"])
        if not op<cl or op.date()!=day or cl.date()!=day:
            raise ValueError("invalid US equity session")
        rows.append(dict(session=day.isoformat(),open_at=op,close_at=cl))
    if not rows or any(a["session"]>=b["session"] or a["close_at"]>=b["open_at"] for a,b in zip(rows,rows[1:])):
        raise ValueError("calendar must be complete, unique and ordered")
    return rows

def load_bars(path,calendar):
    sessions={r["session"]:r for r in calendar};bars={}
    fields=("ticker","session","open","close","volume","available_at","corporate_action")
    for r in csv_rows(path,fields):
        key=(r["ticker"],r["session"])
        if key in bars or r["session"] not in sessions:
            raise ValueError("duplicate bar or session absent from calendar")
        op,cl=float(r["open"]),float(r["close"]);v=int(r["volume"])
        available=timestamp(r["available_at"])
        if not all(math.isfinite(x) and x>0 for x in (op,cl)) or v<0 or available<sessions[r["session"]]["close_at"]:
            raise ValueError("invalid price/volume/availability")
        if r["corporate_action"] not in ("none","split","dividend","other","unknown"):
            raise ValueError("explicit corporate-action status required")
        bars[key]=dict(open=op,close=cl,volume=v,available_at=available,corporate_action=r["corporate_action"])
    return bars

def event_market(event,calendar,bars,*,lookback=21,horizons=(1,5,20),delays=(0,30,60),label_boundary=None):
    if type(lookback) is not int or lookback<3 or not horizons or not delays or any(type(h) is not int or h<1 for h in horizons) or any(type(d) is not int or d<0 for d in delays):
        raise ValueError("invalid horizons/delays/lookback")
    if len(set(horizons))!=len(horizons) or len(set(delays))!=len(delays):
        raise ValueError("unique horizons/delays required")
    cutoff=timestamp(event.as_of)
    if not calendar[0]["open_at"]<=cutoff<calendar[-1]["close_at"]:
        raise ValueError("cutoff outside calendar coverage")
    prior=[s for s in calendar if s["close_at"]<=cutoff][-lookback:]
    features=dict(status="unavailable",bars=[],metrics=None)
    rows=[]
    for s in prior:
        b=bars.get((event.ticker,s["session"]))
        if b is None or b["available_at"]>cutoff or b["corporate_action"]!="none" or b["volume"]<=0:
            break
        rows.append(dict(session=s["session"],ticker=event.ticker,close_at=s["close_at"].isoformat(),
                         available_at=b["available_at"].isoformat(),close=b["close"],volume=b["volume"]))
    if len(prior)==lookback and len(rows)==lookback:
        logret=[math.log(b["close"]/a["close"]) for a,b in zip(rows,rows[1:])]
        features=dict(status="available",bars=rows,metrics=dict(last_close=rows[-1]["close"],
            last_close_to_close_return=rows[-1]["close"]/rows[-2]["close"]-1,
            annualised_log_return_volatility=stdev(logret)*math.sqrt(252)))
    # Outcome entry is strictly after decision time (including explicit latency).
    # h=1 exits at entry-session close. Each delay has its own feasible entry.
    opens=[s["open_at"] for s in calendar]
    boundary=timestamp(label_boundary) if label_boundary else None
    labels=[]
    for delay in delays:
        decision=cutoff+timedelta(minutes=delay)
        index=bisect_right(opens,decision)
        for h in horizons:
            row=dict(delay_minutes=delay,horizon_sessions=h,decision_at=decision.isoformat(),status="unavailable")
            window=calendar[index:index+h]
            if len(window)!=h:
                row["reason"]="calendar_horizon_incomplete"
            elif boundary is not None and window[-1]["close_at"]>=boundary:
                row["reason"]="crosses_split_boundary"
            else:
                values=[bars.get((event.ticker,s["session"])) for s in window]
                if any(b is None for b in values):
                    row["reason"]="missing_bar"
                elif any(b["corporate_action"]!="none" or b["volume"]<=0 for b in values):
                    row["reason"]="corporate_action_or_nontrading"
                elif boundary is not None and any(b["available_at"]>=boundary for b in values):
                    row["reason"]="label_not_available_before_split"
                else:
                    entry=values[0]["open"];exit=values[-1]["close"]
                    row.update(status="available",entry_session=window[0]["session"],
                               entry_at=window[0]["open_at"].isoformat(),entry_price=entry,
                               exit_session=window[-1]["session"],exit_at=window[-1]["close_at"].isoformat(),
                               exit_price=exit,price_return=exit/entry-1,
                               label_available_at=max(b["available_at"] for b in values).isoformat())
            labels.append(row)
    return features,labels

def common_exit_paths(event,calendar,bars,*,horizons=(1,5,20),delays=(0,30,60),label_boundary=None):
    """Common reference mark and exit for all delay alternatives.

    Model an existing position marked at the first open after cutoff.
    Future prices are evaluator-only. No execution or fee estimates.
    """
    cutoff=timestamp(event.as_of)
    opens=[s["open_at"] for s in calendar]
    start=bisect_right(opens,cutoff)
    boundary=timestamp(label_boundary) if label_boundary else None
    paths=[]
    for h in horizons:
        window=calendar[start:start+h]
        base=dict(horizon_sessions=h,status="unavailable")
        if len(window)!=h:
            paths.append(dict(**base,reason="calendar_horizon_incomplete"));continue
        if boundary and window[-1]["close_at"]>=boundary:
            paths.append(dict(**base,reason="crosses_split_boundary"));continue
        values=[bars.get((event.ticker,s["session"])) for s in window]
        if any(v is None for v in values):
            paths.append(dict(**base,reason="missing_bar"));continue
        if any(v["corporate_action"]!="none" or v["volume"]<=0 for v in values):
            paths.append(dict(**base,reason="corporate_action_or_nontrading"));continue
        available=max(v["available_at"] for v in values)
        if boundary and available>=boundary:
            paths.append(dict(**base,reason="label_not_available_before_split"));continue
        mark,exit=values[0]["open"],values[-1]["close"]
        executions=[]
        for delay in delays:
            decision=cutoff+timedelta(minutes=delay)
            j=bisect_right(opens,decision)
            if j>=start+h:
                executions.append(dict(delay_minutes=delay,decision_at=decision.isoformat(),status="not_feasible_before_exit"))
            else:
                executions.append(dict(delay_minutes=delay,decision_at=decision.isoformat(),status="available",
                    execution_at=calendar[j]["open_at"].isoformat(),execution_price=values[j-start]["open"]))
        paths.append(dict(horizon_sessions=h,status="available",mark_at=window[0]["open_at"].isoformat(),
            mark_price=mark,exit_at=window[-1]["close_at"].isoformat(),exit_price=exit,
            hold_price_return=exit/mark-1,label_available_at=available.isoformat(),executions=executions))
    return paths

def reduction_pnl_bps(path,delay_minutes,exposure_bps,fraction,fee_bps=0.):
    """Diagnostic marked-position P&L, same terminal time for all actions.

    Fee on reduced execution notional, no assumption of reinvestment or fill.
    """
    if any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for x in (exposure_bps,fraction,fee_bps)):
        raise ValueError("finite economic terms required")
    if not 0<=exposure_bps<=10000 or not 0<=fraction<=1 or fee_bps<0 or path["status"]!="available":
        raise ValueError("invalid economics or path unavailable")
    mark,exit=path["mark_price"],path["exit_price"]
    hold=exposure_bps*(exit/mark-1)
    if fraction==0:
        return hold
    execution=next((x for x in path["executions"] if x["delay_minutes"]==delay_minutes),None)
    if not execution or execution["status"]!="available":
        raise ValueError("mitigation not feasible before common exit")
    price=execution["execution_price"]
    return exposure_bps*((1-fraction)*(exit/mark-1)+fraction*(price/mark-1)-fraction*price/mark*fee_bps/10000)

def build(split_dir,calendar_path,bars_path,public_dir,private_dir,*,provider,archive_id,calendar_id,allow_assumed=False):
    if not allow_assumed or not all(x.strip() for x in (provider,archive_id,calendar_id)):
        raise ValueError("explicit assumed availability and provider/calendar provenance required")
    root=Path(split_dir);m=read(root/"manifest.json")
    if m["kind"]!="sealed_earnings_split_v1":
        raise ValueError("sealed split required")
    if Path(public_dir).resolve()==Path(private_dir).resolve() or Path(public_dir).resolve() in Path(private_dir).resolve().parents or Path(private_dir).resolve() in Path(public_dir).resolve().parents:
        raise ValueError("public/private directories must be disjoint")
    calendar=load_calendar(calendar_path);bars=load_bars(bars_path,calendar)
    public=[];private=[]
    for entry in m["events"]:
        e=safe_event(root,entry)
        features,labels=event_market(e,calendar,bars,label_boundary=m["label_boundary"])
        public.append(dict(event_id=e.event_id,event_sha256=entry["sha256"],as_of=e.as_of,ticker=e.ticker,
            provider=provider,archive_id=archive_id,calendar_id=calendar_id,
            availability_basis="user_supplied_assumed",price_basis="unadjusted_close",**features))
        private.append(dict(event_id=e.event_id,event_sha256=entry["sha256"],labels=labels,
            common_exit_paths=common_exit_paths(e,calendar,bars,label_boundary=m["label_boundary"])))
    pub=prepare_output_dir(public_dir);priv=prepare_output_dir(private_dir)
    atomic_json(pub/"market_features.json",dict(kind="market_features_v1",split=m["split"],events=public,
        note="Strict completed sessions only. Missing or corporate-action lookback yields unavailable."))
    atomic_json(priv/"outcomes_PRIVATE.json",dict(kind="market_price_outcomes_v1",split=m["split"],
        bars_sha256=sha(bars_path),calendar_sha256=sha(calendar_path),dataset_sha256=fingerprint(m),
        provider=provider,archive_id=archive_id,calendar_id=calendar_id,events=private,
        note="Gross price returns plus common-mark/common-exit paths; no executable fill guarantee, estimated transaction costs or dividends. Private evaluator only."))
    return dict(events=len(public),feature_available=sum(x["status"]=="available" for x in public),
                labels_available=sum(y["status"]=="available" for x in private for y in x["labels"]),
                labels_requested=sum(len(x["labels"]) for x in private))

def cli():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("split","calendar","bars","public-dir","private-dir","provider","archive-id","calendar-id"):
        p.add_argument("--"+n,required=True)
    p.add_argument("--allow-assumed-availability",action="store_true")
    a=p.parse_args()
    print(json.dumps(build(a.split,a.calendar,a.bars,a.public_dir,a.private_dir,provider=a.provider,
        archive_id=a.archive_id,calendar_id=a.calendar_id,allow_assumed=a.allow_assumed_availability),indent=2))
