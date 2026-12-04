"""Replay real frozen evidence through a declared hypothetical decision model.

The model is not fitted to the event. Unsupported observed categories
cause explicit abstention rather than a fabricated posterior or trade.
"""
import argparse
from copy import deepcopy
import json
from .channels import read
from .budget import atomic_json
from .evidence import Event
from .pilot_run import fingerprint
from .sweep import prepare_output_dir
from .sequential import Investigation,Terms,TERMINAL
from .decision import JointModel,State,fit_planner
from .features import encode,crosscheck

def run(event,terms,spec,rules,*,xbrl=None,market=None,allow_assumed=False,alpha=.95,lam=.5,mode="exact"):
    if rules.get("kind")!="hypothetical_feature_rules":
        raise ValueError("explicit hypothetical feature rules required")
    env=Investigation(event,terms,xbrl=xbrl,market=market,allow_assumed=allow_assumed)
    # Marginalise channels unavailable at the initial decision, never treat
    # not acquired as an observed negative signal.
    projected=deepcopy(spec)
    projected["channels"]=[c for c in spec["channels"] if c in env.actions()]
    if "stress" in projected["channels"]:
        raise ValueError("deterministic stress channel not supported as predictive evidence")
    for a in projected["atoms"]:
        a["signals"]={c:a["signals"][c] for c in projected["channels"]}
    model=JointModel(projected,terms,event.exposure_bps)
    planner,prior_metrics=fit_planner(model,alpha,lam,mode)
    state=State();trace=[];status="complete";reason=None
    while True:
        distribution=[dict(asset_return=r,weight=p) for r,p in model.distribution(state)]
        action=planner(state)
        if action not in env.actions():
            raise ArithmeticError("planner and independent action mask disagree")
        row=dict(action=action,elapsed=env.elapsed,conditional_scenario_distribution=distribution,
                 conditional_action_values=planner.action_values(state),action_value_kind=planner.action_value_kind)
        if action in TERMINAL:
            env.step(action)
            trace.append(row)
            break
        visible=env.step(action)
        signal,features=encode(visible,action,rules)
        row.update(observed_signal=signal,features=features)
        trace.append(row)
        candidate=model.advance(state,action,signal)
        try:
            model.posterior(candidate)
        except ValueError:
            status="abstained"
            reason="observation outside declared hypothetical model support"
            break
        state=candidate
    return dict(status=status,reason=reason,decision=env.decision,trace=trace,
                acquired_channels=sorted(env.observations),cost_bps=env.cost,elapsed=env.elapsed,
                crosschecks=crosscheck(env.observe()) if {"primary","xbrl"}<=set(env.observations) else [],
                enabled_channels=list(model.channels),eta_bps=planner.eta,policy_eta_bps=planner.eta,
                evaluation_eta_bps=prior_metrics["evaluation_eta_bps"],prior_model_metrics=prior_metrics,
                note="Actual frozen observations; conditional probabilities and economics are hypothetical, not calibrated. No realised financial outcome evaluated.")

def cli():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("event","terms","model","rules","output-dir"):
        p.add_argument("--"+n,required=True)
    p.add_argument("--xbrl")
    p.add_argument("--market")
    p.add_argument("--alpha",type=float,default=.95)
    p.add_argument("--lambda",dest="lam",type=float,default=.5)
    p.add_argument("--mode",choices=("exact","myopic","fixed","stop"),default="exact")
    p.add_argument("--allow-assumed-availability",action="store_true")
    a=p.parse_args()
    e=Event.from_dict(read(a.event)).validate(a.allow_assumed_availability)
    terms,spec,rules=map(read,(a.terms,a.model,a.rules))
    x=read(a.xbrl) if a.xbrl else None
    m=read(a.market) if a.market else None
    result=run(e,Terms.from_dict(terms),spec,rules,xbrl=x,market=m,
               allow_assumed=a.allow_assumed_availability,alpha=a.alpha,lam=a.lam,mode=a.mode)
    root=prepare_output_dir(a.output_dir)
    atomic_json(root/"conditioned_replay.json",dict(kind="historical_observations_hypothetical_beliefs",
        event_id=e.event_id,event_sha256=fingerprint(e.to_dict()),terms_sha256=fingerprint(terms),
        model_sha256=fingerprint(spec),rules_sha256=fingerprint(rules),xbrl_sha256=fingerprint(x) if x else None,
        market_sha256=fingerprint(m) if m else None,alpha=a.alpha,lambda_value=a.lam,mode=a.mode,**result))
    print(json.dumps({k:result[k] for k in ("status","decision","acquired_channels","cost_bps","elapsed","crosschecks")},indent=2))
