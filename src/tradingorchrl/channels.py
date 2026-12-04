"""Phase 2E channel collection/import. Original E01 files remain immutable."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
from .budget import atomic_json
from .evidence import Event
from .edgar import Edgar
from .pilot_run import fingerprint
from .sweep import prepare_output_dir
from .xbrl import requests_from_inventory,filing_metadata,select_fact,reconcile
from .market import snapshot

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def collect_xbrl(event,inventory,quarter_starts,out,client,allow_assumed):
    if not allow_assumed:
        raise ValueError("assumed historical availability must be explicit")
    if inventory["event_id"]!=event.event_id:
        raise ValueError("inventory/event mismatch")
    requests=requests_from_inventory(inventory,quarter_starts)
    if not requests:
        raise ValueError("no mapped facts")
    url=f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(event.cik):010d}.json"
    raw=client.fetch(url)
    facts=json.loads(raw)
    if int(facts["cik"])!=int(event.cik):
        raise ValueError("CIK mismatch")
    metadata=filing_metadata(client,event.cik,min(r["start"] or r["end"] for r in requests),event.as_of[:10])
    selected=[select_fact(facts,metadata,r,event.as_of,allow_assumed=allow_assumed) for r in requests]
    root=prepare_output_dir(out)
    # Audit only: includes observations from after cutoff. Never pass to a worker.
    (root/"companyfacts_PRIVATE_RAW.json").write_bytes(raw)
    atomic_json(root/"filings_PRIVATE_RAW.json",metadata)
    public=dict(event_id=event.event_id,event_sha256=fingerprint(event.to_dict()),as_of=event.as_of,
                channel="xbrl",availability_basis="assumed_lag_24h",source_url=url,
                retrieved_at=datetime.now(timezone.utc).isoformat(),raw_sha256=hashlib.sha256(raw).hexdigest(),
                facts=selected,note="Retrospective Company Facts filtered by exact period and accession acceptance; not historical archive or independent issuer.")
    atomic_json(root/"xbrl_snapshot.json",public)
    atomic_json(root/"reconciliation_PRIVATE.json",reconcile(inventory,selected))
    return public

def cli():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="cmd",required=True)
    x=sub.add_parser("xbrl")
    for name in ("event","inventory","quarter-starts","output-dir"):
        x.add_argument("--"+name,required=True)
    x.add_argument("--allow-assumed-availability",action="store_true")
    m=sub.add_parser("market")
    for name in ("event","csv","provider","archive-id","output-dir"):
        m.add_argument("--"+name,required=True)
    m.add_argument("--lookback",type=int,default=21)
    m.add_argument("--allow-assumed-availability",action="store_true")
    a=p.parse_args()
    event=Event.from_dict(read(a.event)).validate(a.allow_assumed_availability)
    if a.cmd=="xbrl":
        r=collect_xbrl(event,read(a.inventory),read(a.quarter_starts),a.output_dir,
                       Edgar(os.environ.get("SEC_USER_AGENT","")),a.allow_assumed_availability)
        from collections import Counter
        print(json.dumps(dict(event_id=event.event_id,status_counts=dict(Counter(f["status"] for f in r["facts"]))),indent=2))
    else:
        r=snapshot(a.csv,event.ticker,event.as_of,provider=a.provider,archive_id=a.archive_id,
                   allow_assumed=a.allow_assumed_availability,lookback=a.lookback)
        r.update(event_id=event.event_id,event_sha256=fingerprint(event.to_dict()),
                 raw_sha256=hashlib.sha256(Path(a.csv).read_bytes()).hexdigest())
        root=prepare_output_dir(a.output_dir)
        atomic_json(root/"market_snapshot.json",r)
        print(json.dumps(dict(event_id=event.event_id,status=r["status"],metrics=r["metrics"]),indent=2))
