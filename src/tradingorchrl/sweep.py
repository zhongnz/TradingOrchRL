"""Multi-seed synthetic research sweep; outputs run JSON and CSV diagnostics."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
from .experiment import main as experiment
from .plots import plot_frontier, plot_convergence

def write_csv(path,rows):
    if not rows:
        return
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def pareto(rows):
    """Non-dominated points among sampled settings, not a continuous frontier."""
    return [not any(q["mean_economic_cost_bps"]<=p["mean_economic_cost_bps"] and
                    q["mean_es_bps"]<=p["mean_es_bps"] and
                    (q["mean_economic_cost_bps"]<p["mean_economic_cost_bps"] or
                     q["mean_es_bps"]<p["mean_es_bps"]) for q in rows)
            for p in rows]

def aggregate(points):
    groups={}
    for p in points:
        groups.setdefault((p["policy"],p["lambda"]),[]).append(p)
    rows=[]
    for (policy,lam),ps in sorted(groups.items()):
        row=dict(policy=policy,lambda_value=lam,seeds=len(ps))
        for field in ("economic_cost_bps","es_bps","objective_bps","optimality_gap_bps","delta_es_bps"):
            x=[p[field] for p in ps]
            row["mean_"+field]=float(np.mean(x))
            row["sd_"+field]=float(np.std(x,ddof=1)) if len(x)>1 else None
        rows.append(row)
    for policy in sorted({r["policy"] for r in rows}):
        subset=[r for r in rows if r["policy"]==policy]
        for r,flag in zip(subset,pareto(subset)):
            r["nondominated_within_policy"]=flag
    return rows

def prepare_output_dir(path):
    """Never mix experiment generations or delete existing user outputs."""
    out=Path(path)
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"output directory is not empty: {out}; choose a new directory")
    return out


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",default="42,44,46")
    parser.add_argument("--lambdas",default="0,0.05,0.1,0.25,0.5,1")
    parser.add_argument("--alpha",type=float,default=.95)
    parser.add_argument("--episodes",type=int,default=500)
    parser.add_argument("--batches",type=int,default=50)
    parser.add_argument("--batch-size",type=int,default=256)
    parser.add_argument("--checkpoint-every",type=int,default=10)
    parser.add_argument("--learning-rate",type=float,default=.02)
    parser.add_argument("--output-dir",default="results/sweep")
    parser.add_argument("--trajectories",action="store_true")
    args=parser.parse_args(argv)
    try:
        seeds=[int(x) for x in args.seeds.split(",")]
        lambdas=[float(x) for x in args.lambdas.split(",")]
        if len(set(seeds))!=len(seeds) or len(set(lambdas))!=len(lambdas) or any(s<0 for s in seeds) or any(not math.isfinite(l) or l<0 for l in lambdas):
            raise ValueError
    except ValueError:
        parser.error("provide unique nonnegative seeds and finite nonnegative lambdas")
    if not 0<args.alpha<1 or args.episodes<1 or args.batches<1 or args.batch_size<2 or args.checkpoint_every<0 or not math.isfinite(args.learning_rate) or args.learning_rate<=0:
        parser.error("invalid experiment parameters")
    try:
        out=prepare_output_dir(args.output_dir)
    except (OSError,ValueError) as exc:
        parser.error(str(exc))
    points=[]
    curves=[]
    for seed in seeds:
        for i,lam in enumerate(lambdas):
            path=out/f"seed_{seed}_lambda_{i}.json"
            options=["--seed",str(seed),"--lambda",str(lam),"--alpha",str(args.alpha),
                     "--episodes",str(args.episodes),"--batches",str(args.batches),
                     "--batch-size",str(args.batch_size),"--checkpoint-every",str(args.checkpoint_every),
                     "--learning-rate",str(args.learning_rate),"--stress","--output",str(path)]
            if args.trajectories:
                options.append("--trajectories")
            r=experiment(options,quiet=True)
            for name,p in r["exact_policies"].items():
                points.append({"seed":seed,"lambda":lam,"policy":name,
                               "economic_cost_bps":p["mean_cost_bps"]+p["mean_regret_bps"],
                               "es_bps":p["es_bps"],"objective_bps":p["objective_bps"],
                               "optimality_gap_bps":p["optimality_gap_bps"],
                               "delta_es_bps":r["exact_stress_corrupted_news"][name]["delta_es_bps"]})
            for name,checkpoints in r["convergence"].items():
                for c in checkpoints:
                    curves.append({"seed":seed,"lambda":lam,"policy":name,**c})
            print(f"Completed synthetic seed={seed} lambda={lam}",flush=True)
    write_csv(out/"exact_points.csv",points)
    frontier=aggregate(points)
    write_csv(out/"risk_frontier.csv",frontier)
    plot_frontier(out/"risk_frontier.svg",frontier)
    if curves:
        plot_convergence(out/"convergence.svg",curves)
    write_csv(out/"convergence.csv",curves)
    (out/"manifest.json").write_text(json.dumps(dict(config=vars(args),
        note="Exact conditional-on-fitted-synthesis simulator results; across-seed SD is not a confidence interval. No real financial validation.",
        runs=len(seeds)*len(lambdas)),indent=2)+"\n")
    return points

def cli():
    main()

if __name__=="__main__":
    cli()
