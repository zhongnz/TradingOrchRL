"""Run exact scenario-model VOI baselines without network/model calls."""
import argparse
import json
from pathlib import Path
from .budget import atomic_json
from .channels import read
from .decision import JointModel,compare
from .pilot_run import fingerprint
from .sequential import Terms
from .sweep import prepare_output_dir,write_csv

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("terms","models","output-dir"):
        p.add_argument("--"+n,required=True)
    p.add_argument("--exposure-bps",type=float,default=500.)
    p.add_argument("--alpha",type=float,default=.95)
    p.add_argument("--lambdas",default="0,0.025,0.05,0.1,0.5,1")
    a=p.parse_args(argv)
    terms=read(a.terms)
    specs=read(a.models)
    lams=[float(v) for v in a.lambdas.split(",")]
    if len(lams)!=len(set(lams)) or not specs["models"]:
        p.error("unique lambdas and nonempty model suite required")
    names=[s["name"] for s in specs["models"]]
    if len(names)!=len(set(names)):
        p.error("unique model names required")
    out=prepare_output_dir(a.output_dir)
    rows=[]
    for spec in specs["models"]:
        m=JointModel(spec,Terms.from_dict(terms),a.exposure_bps)
        for lam in lams:
            rows.extend(dict(model=spec["name"],lambda_value=lam,alpha=a.alpha,**r) for r in compare(m,a.alpha,lam))
    atomic_json(out/"voi.json",dict(kind="hypothetical_joint_model_diagnostic",
        terms_sha256=fingerprint(terms),models_sha256=fingerprint(specs),exposure_bps=a.exposure_bps,
        results=rows,note="Model-known in-distribution oracle comparison only; no fitted probabilities or real return evidence."))
    keys=("model","lambda_value","alpha","policy","root_action","mean_cost_bps","mean_regret_bps",
          "mean_pnl_bps","mean_net_pnl_bps","mean_elapsed","expected_acquisitions","hedge_rate","var_bps",
          "es_bps","objective_bps","eta_bps","ru_objective_bps","policy_eta_bps","evaluation_eta_bps",
          "ru_objective_at_policy_eta_bps","ru_objective_at_evaluation_eta_bps")
    write_csv(out/"summary.csv",[{k:r[k] for k in keys} for r in rows])
    print(json.dumps([{k:r[k] for k in ("model","lambda_value","policy","root_action","objective_bps","expected_acquisitions")} for r in rows],indent=2))
    return rows
def cli():
    main()
if __name__=="__main__":
    cli()
