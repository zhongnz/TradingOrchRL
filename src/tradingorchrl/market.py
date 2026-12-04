"""Import timestamped daily close observations from a licensed/local archive.

No network provider, adjusted-price backfill, guessed session times or
future outcome data in the policy snapshot. Provider provenance is mandatory.
"""
from dataclasses import dataclass,asdict
import csv
import math
from statistics import stdev
from .evidence import timestamp

@dataclass(frozen=True)
class Bar:
    ticker:str
    session:str
    close_at:str
    available_at:str
    close:float
    volume:int

def snapshot(csv_path,ticker,cutoff,*,provider,archive_id,allow_assumed=False,lookback=21):
    from datetime import date
    if not provider.strip() or not archive_id.strip() or not allow_assumed:
        raise ValueError("provider, archive provenance and explicit assumed availability required")
    if type(lookback) is not int or lookback<2:
        raise ValueError("lookback >= 2 required")
    asof=timestamp(cutoff)
    rows=[]
    seen=set()
    with open(csv_path,newline="",encoding="utf-8-sig") as f:
        reader=csv.DictReader(f)
        expected={"ticker","session","close_at","available_at","close","volume"}
        if set(reader.fieldnames or [])!=expected:
            raise ValueError("market CSV requires exact schema")
        for r in reader:
            if r["ticker"]!=ticker:
                continue
            close_at,available=timestamp(r["close_at"]),timestamp(r["available_at"])
            session=date.fromisoformat(r["session"])
            # UTC timestamps may be next day for some exchanges; don't infer
            # exchange calendar. Validate row order and declared timestamps.
            if close_at>available:
                raise ValueError("market availability before close")
            if available>asof:
                continue
            if session in seen:
                raise ValueError("duplicate eligible market session")
            seen.add(session)
            c,v=float(r["close"]),int(r["volume"])
            if not math.isfinite(c) or c<=0 or v<0:
                raise ValueError("invalid price/volume")
            rows.append(Bar(ticker,r["session"],close_at.isoformat(),available.isoformat(),c,v))
    rows.sort(key=lambda r:r.session)
    if any(timestamp(a.close_at)>=timestamp(b.close_at) for a,b in zip(rows,rows[1:])):
        raise ValueError("session and time ordering disagree")
    rows=rows[-lookback:]
    returns=[math.log(b.close/a.close) for a,b in zip(rows,rows[1:])]
    return dict(ticker=ticker,as_of=asof.isoformat(),provider=provider,archive_id=archive_id,
                availability_basis="user_supplied_assumed",price_basis="unadjusted_close",
                status="available" if rows else "unavailable",bars=[asdict(b) for b in rows],
                metrics=dict(last_close=rows[-1].close if rows else None,observations=len(rows),
                             last_close_to_close_return=rows[-1].close/rows[-2].close-1 if len(rows)>=2 else None,
                             annualised_log_return_volatility=stdev(returns)*math.sqrt(252) if len(returns)>=2 else None),
                note="No exchange-calendar/corporate-action verification. Raw price moves may include splits. Not total returns; availability supplied by archive.")
