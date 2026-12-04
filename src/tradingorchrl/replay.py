"""CLI for offline channel replay and explicitly hypothetical scenario economics."""
import argparse
import json
from pathlib import Path
from .channels import read
from .budget import atomic_json
from .evidence import Event
from .pilot_run import fingerprint
from .sweep import prepare_output_dir
from .sequential import Terms,compare

def cli():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("event","terms","outcomes","output-dir"):
        p.add_argument("--"+n,required=True)
    p.add_argument("--xbrl")
    p.add_argument("--market")
    p.add_argument("--allow-assumed-availability",action="store_true")
    p.add_argument("--alpha",type=float,default=.95)
    p.add_argument("--lambda",dest="lam",type=float,default=.5)
    p.add_argument("--market-threshold",type=float,default=-.02)
    a=p.parse_args()
    e=Event.from_dict(read(a.event)).validate(a.allow_assumed_availability)
    terms=read(a.terms);outcomes=read(a.outcomes)
    x=read(a.xbrl) if a.xbrl else None
    m=read(a.market) if a.market else None
    results=compare(e,Terms.from_dict(terms),outcomes,xbrl=x,market=m,
                    allow_assumed=a.allow_assumed_availability,alpha=a.alpha,lam=a.lam,threshold=a.market_threshold)
    root=prepare_output_dir(a.output_dir)
    atomic_json(root/"replay.json",dict(kind="hypothetical_economic_diagnostic",event_id=e.event_id,
                event_sha256=fingerprint(e.to_dict()),terms_sha256=fingerprint(terms),
                outcomes_sha256=fingerprint(outcomes),xbrl_sha256=fingerprint(x) if x else None,
                market_sha256=fingerprint(m) if m else None,threshold=a.market_threshold,results=results,
                note="Historical observations + hypothetical scenario distribution/costs; not a calibrated model, historical backtest, or investment recommendation."))
    print(json.dumps([dict(policy=r["policy"],**r["metrics"]) for r in results],indent=2))
