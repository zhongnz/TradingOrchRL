"""Reproducible synthetic smoke experiments, not empirical financial results."""
import argparse
import json
from pathlib import Path
import numpy as np
from .core import (Action, Model, State, CONTEXTS, Simulator, available, features)
from .planning import Planner, oracle, loss_support
from .policies import fixed, heuristic, LinearPolicy, run_episode
from .risk import expected_shortfall, objective
from .exact import exact_evaluate

def fit_model(seed, n=1024, truth=Model()):
    """Labelled synthetic development draws; no test outcomes or real calibration."""
    rng = np.random.default_rng(seed)
    counts = np.ones((len(Action),2,2)) # correct / incorrect pseudocounts
    positives = 1
    for _ in range(n):
        c = CONTEXTS[int(rng.integers(len(CONTEXTS)))]
        z = int(rng.random()<truth.prior)
        positives += z
        # Randomly sample one potential worker per labelled event.
        a = int(rng.choice([0,1,2,3,5]))
        y = int(rng.random()<truth.positive(c,a,z))
        counts[a,c.reliability,int(y!=z)] += 1
    acc = counts[:,:,0]/counts.sum(axis=2)
    return Model(positives/(n+2),tuple(map(tuple,acc.tolist())))

def evaluate(policy,seeds,truth,synthesis,*,action_seed=None):
    """Pair exogenous scenario and policy noise separately by episode index.

    A fresh action RNG per episode prevents variable trajectory lengths from
    shifting later clean/stress pairs. Matching uniforms does not require
    matching actions when observations or available actions differ.
    """
    if isinstance(policy,LinearPolicy):
        if action_seed is None:
            raise ValueError("stochastic evaluation requires an independent action seed")
        children = np.random.SeedSequence(action_seed).spawn(len(seeds))
        return [run_episode(policy,int(seed),truth,synthesis,
                            action_rng=np.random.default_rng(child))
                for seed,child in zip(seeds,children)]
    return [run_episode(policy,int(seed),truth,synthesis) for seed in seeds]

def macro(arm):
    chains = ((),(Action.NEWS,),(Action.PRIMARY,Action.VERIFY),
              (Action.NEWS,Action.PRIMARY,Action.VERIFY,Action.STRESS),
              (Action.ESCALATE,))
    def choose(s):
        return next((a for a in chains[arm] if a in available(s)),Action.STOP)
    return choose

def fit_bandit(seeds,truth,synthesis):
    # Epsilon-free uniform exploration of discrete macro-actions, synthetic training only.
    sums = {c:np.zeros(5) for c in CONTEXTS}
    counts = {c:np.zeros(5) for c in CONTEXTS}
    for i,seed in enumerate(seeds):
        env = Simulator(truth,synthesis)
        s = env.reset(int(seed))
        c,arm = s.context,i%5
        while not env.finished:
            s,_,_,info = env.step(macro(arm)(s))
        sums[c][arm] += info["total_cost"]+info["regret"]
        counts[c][arm] += 1
    choices = {c:int(np.argmin(np.divide(sums[c],counts[c],out=np.full(5,np.inf),where=counts[c]>0)))
               for c in CONTEXTS}
    return lambda s: macro(choices[s.context])(s)

def tune_myopic(model,synthesis,validation,truth,alpha,lam):
    # Evaluate the actual repeated-myopic policy on validation episodes.
    candidates = [0.] if lam==0 else loss_support(model,synthesis)
    best = None
    for eta in candidates:
        p = Planner(model,synthesis,eta,alpha,lam,myopic=True)
        val = objective(evaluate(p,validation,truth,synthesis),alpha,lam)
        if best is None or val<best[0]:
            best = (val,p)
    return best[1]

def summarize(rows,alpha,lam):
    return dict(episodes=len(rows),
                mean_cost_bps=float(np.mean([r["total_cost"] for r in rows])),
                mean_regret_bps=float(np.mean([r["regret"] for r in rows])),
                mean_downside_bps=float(np.mean([r["downside"] for r in rows])),
                es_bps=expected_shortfall([r["downside"] for r in rows],alpha),
                objective_bps=objective(rows,alpha,lam))

def main(argv=None, *, quiet=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--episodes",type=int,default=500)
    parser.add_argument("--batches",type=int,default=20)
    parser.add_argument("--batch-size",type=int,default=256)
    parser.add_argument("--alpha",type=float,default=.95)
    parser.add_argument("--lambda",dest="lam",type=float,default=.5)
    parser.add_argument("--output",default="results/smoke.json")
    parser.add_argument("--stress",action="store_true",help="Evaluate clean-trained frozen policies under a corrupted news channel")
    parser.add_argument("--checkpoint-every",type=int,default=0,help="Exact diagnostic every N updates, including initial/final; 0 disables")
    parser.add_argument("--learning-rate",type=float,default=.02)
    parser.add_argument("--trajectories",action="store_true",help="Save paired per-episode terminal metrics and action traces")
    args=parser.parse_args(argv)
    if args.episodes<1 or args.batches<1 or args.batch_size<2 or not 0<args.alpha<1 or not np.isfinite(args.lam) or args.lam<0 or args.checkpoint_every<0 or not np.isfinite(args.learning_rate) or args.learning_rate<=0:
        parser.error("invalid experiment parameters")
    streams=np.random.SeedSequence(args.seed).spawn(7)
    def seeds(i,n):
        return np.random.default_rng(streams[i]).integers(0,2**63-1,size=n)
    truth=Model()
    synthesis=fit_model(int(seeds(0,1)[0]),truth=truth)
    validation=seeds(1,max(128,args.episodes))
    test=seeds(2,args.episodes)
    a,l=args.alpha,args.lam
    bandit=fit_bandit(seeds(3,args.batches*args.batch_size),truth,synthesis)
    h_candidates=[(e,d) for e in (50,200,800) for d in (2,4,10)]
    e,d=min(h_candidates,key=lambda ed: objective(evaluate(lambda s:heuristic(s,*ed),validation,truth,synthesis),a,l))
    policies={"E1_fixed":fixed,"E2_heuristic":lambda s:heuristic(s,e,d),
              "E3_macro_bandit":bandit,
              "E4a_estimated_myopic":tune_myopic(synthesis,synthesis,validation,truth,a,0.),
              "E4b_estimated_risk_myopic":tune_myopic(synthesis,synthesis,validation,truth,a,l),
              "oracle_myopic":tune_myopic(truth,synthesis,validation,truth,a,0.),
              "oracle_risk_myopic":tune_myopic(truth,synthesis,validation,truth,a,l)}
    opt0,p0=oracle(truth,synthesis,a,0.)
    opt1,p1=oracle(truth,synthesis,a,l)
    policies.update(oracle_dp=p0,oracle_risk_dp=p1)
    dim=len(features(State(CONTEXTS[0])))
    histories={}
    convergence={}
    for name,weight,i in (("E5_rl",0.,4),("E6_risk_rl",l,5)):
        seed=int(seeds(i,1)[0])
        p=LinearPolicy(dim,seed)
        reference=opt0 if weight==0 else opt1
        checkpoints=[]
        def checkpoint(batch,policy):
            if args.checkpoint_every and (batch%args.checkpoint_every==0 or batch==args.batches):
                row=exact_evaluate(policy,truth,synthesis,a,weight)
                checkpoints.append(dict(batch=batch,gradient_episodes=batch*args.batch_size,
                                        total_training_episodes=batch*args.batch_size*(2 if weight else 1),
                                        objective_bps=row["objective_bps"],es_bps=row["es_bps"],
                                        optimality_gap_bps=row["objective_bps"]-reference))
        histories[name]=p.train(truth,synthesis,args.batches,args.batch_size,a,weight,
                                lr=args.learning_rate,seed=seed,checkpoint=checkpoint)
        convergence[name]=checkpoints
        policies[name]=p
    report=dict(kind="synthetic_smoke_not_financial_evidence",config=vars(args),
                exact_model_objectives_bps={"risk_neutral":opt0,"risk_sensitive":opt1},
                estimated_model={"prior":synthesis.prior,"accuracy":synthesis.accuracy},
                heuristic={"exposure_threshold":e,"half_life_threshold":d},
                training=histories,convergence=convergence,policies={},exact_policies={})
    # Independent evaluation action stream; pair within and across stochastic policies.
    evaluation_action_seed = int(seeds(6,1)[0])
    report["rng_protocol"] = "spawned_training_streams_episode_paired_v2"
    report["evaluation_action_seed"] = evaluation_action_seed
    stressed = Model(truth.prior,((.30,.45),*truth.accuracy[1:]))
    for name,p in policies.items():
        rows=evaluate(p,test,truth,synthesis,action_seed=evaluation_action_seed)
        result=summarize(rows,a,l)
        result["eta"]=getattr(p,"eta",None)
        report["policies"][name]=result
        exact=exact_evaluate(p,truth,synthesis,a,l)
        exact["optimality_gap_bps"]=exact["objective_bps"]-opt1
        report["exact_policies"][name]=exact
        if exact["optimality_gap_bps"] < -1e-8:
            raise ArithmeticError(f"{name} beats the exact population optimum")
        if args.trajectories:
            report.setdefault("episodes_clean",{})[name]=rows
        if args.stress:
            stress_rows=evaluate(p,test,stressed,synthesis,action_seed=evaluation_action_seed)
            stress=summarize(stress_rows,a,l)
            stress["delta_es_bps"]=stress["es_bps"]-result["es_bps"]
            report.setdefault("stress_corrupted_news",{})[name]=stress
            exact_stress=exact_evaluate(p,stressed,synthesis,a,l)
            exact_stress["delta_es_bps"]=exact_stress["es_bps"]-exact["es_bps"]
            report.setdefault("exact_stress_corrupted_news",{})[name]=exact_stress
            if args.trajectories:
                report.setdefault("episodes_stress",{})[name]=stress_rows
    if abs(report["exact_policies"]["oracle_risk_dp"]["objective_bps"]-opt1)>1e-8:
        raise ArithmeticError("risk-sensitive DP and independent evaluator disagree")
    neutral=report["exact_policies"]["oracle_dp"]
    if abs(neutral["mean_cost_bps"]+neutral["mean_regret_bps"]-opt0)>1e-8:
        raise ArithmeticError("risk-neutral DP and independent evaluator disagree")
    path=Path(args.output)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    if not quiet:
        print(json.dumps(report["policies"],indent=2))
    return report

def cli():
    main()

if __name__=="__main__":
    cli()
