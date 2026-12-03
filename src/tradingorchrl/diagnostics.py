"""Model-informed debugging controls, explicitly NOT model-free competitors."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from .core import Action, State, CONTEXTS, COST, features, outcomes, done_after, terminal, Model
from .exact import exact_evaluate
from .experiment import fit_model
from .planning import oracle
from .policies import LinearPolicy
from .risk import ru_penalty

def exact_gradient(policy,model,synthesis,eta,alpha,lam):
    """Gradient of fixed-eta expected transformed cost, no monetary scaling.

    Forward public-state visitation and backward value recursion. The simulator
    likelihoods are privileged debugging information, not an RL training input.
    """
    @lru_cache(None)
    def stop(s):
        p=model.posterior(s)
        return sum(w*(r["regret"]+ru_penalty(r["downside"],eta,alpha,lam))
                   for z,w in ((0,1-p),(1,p)) for r in (terminal(s,z,synthesis),))
    @lru_cache(None)
    def dist(s):
        return policy.distribution(s)
    @lru_cache(None)
    def q(s,a):
        if a==Action.STOP:
            return stop(s)
        return COST[a]+sum(w*(stop(n) if done_after(a,n) else value(n))
                           for w,n in outcomes(s,a,model))
    @lru_cache(None)
    def value(s):
        _,valid,p=dist(s)
        return sum(float(w)*q(s,Action(a)) for a,w in zip(valid,p))
    grad=np.zeros_like(policy.weights)
    def visit(s,mass):
        x,valid,probs=dist(s)
        v=value(s)
        for a,prob in zip(valid,probs):
            a=Action(a)
            wa=mass*float(prob)
            if wa==0:
                continue
            grad[a]+=wa*(q(s,a)-v)*x
            if a!=Action.STOP:
                for w,n in outcomes(s,a,model):
                    if w and not done_after(a,n):
                        visit(n,wa*w)
    for c in CONTEXTS:
        visit(State(c),1/len(CONTEXTS))
    return grad

def oracle_examples(planner,model):
    """Oracle-visited public states and occupancy weights."""
    rows={}
    def visit(s,mass):
        a=planner(s)
        rows[s]=rows.get(s,0.)+mass
        if a!=Action.STOP:
            for w,n in outcomes(s,a,model):
                if w and not done_after(a,n):
                    visit(n,mass*w)
    for c in CONTEXTS:
        visit(State(c),1/len(CONTEXTS))
    return [(s,planner(s),w) for s,w in rows.items()]

def imitate_oracle(policy,examples,steps=300,lr=1.):
    """Occupancy-weighted masked cross entropy; capacity probe, not RL."""
    total=sum(w for _,_,w in examples)
    for _ in range(steps):
        g=np.zeros_like(policy.weights)
        for s,a,w in examples:
            x,valid,p=policy.distribution(s)
            g[valid]+=w*p[:,None]*x
            g[a]-=w*x
        policy.weights-=lr*g/total
    def greedy(s):
        _,valid,p=policy.distribution(s)
        return Action(valid[int(np.argmax(p))])
    accuracy=sum(w for s,a,w in examples if greedy(s)==a)/total
    return greedy,accuracy

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--alpha",type=float,default=.95)
    parser.add_argument("--lambda",dest="lam",type=float,default=.5)
    parser.add_argument("--updates",type=int,default=100)
    parser.add_argument("--batch-size",type=int,default=256)
    parser.add_argument("--learning-rate",type=float,default=.02)
    parser.add_argument("--checkpoint-every",type=int,default=10)
    parser.add_argument("--output",default="results/diagnostics.json")
    args=parser.parse_args(argv)
    if args.seed<0 or not 0<args.alpha<1 or not np.isfinite(args.lam) or args.lam<0 or args.updates<1 or args.batch_size<2 or args.checkpoint_every<1 or not np.isfinite(args.learning_rate) or args.learning_rate<=0:
        parser.error("invalid diagnostic settings")
    streams=np.random.SeedSequence(args.seed).spawn(7)
    # Match experiment.py's synthetic synthesis fit and E6 training root.
    def seed(i):
        return int(np.random.default_rng(streams[i]).integers(0,2**63-1,size=1)[0])
    truth=Model()
    synthesis=fit_model(seed(0),truth=truth)
    alpha,lam=args.alpha,args.lam
    optimum,planner=oracle(truth,synthesis,alpha,lam)
    dim=len(features(State(CONTEXTS[0])))
    def metric(policy):
        r=exact_evaluate(policy,truth,synthesis,alpha,lam)
        return dict(objective_bps=r["objective_bps"],optimality_gap_bps=r["objective_bps"]-optimum,
                    es_bps=r["es_bps"],economic_cost_bps=r["mean_cost_bps"]+r["mean_regret_bps"],
                    expected_actions=r["expected_actions"])
    sample=LinearPolicy(dim,seed(5))
    exact=LinearPolicy(dim,seed(5))
    imitation=LinearPolicy(dim)
    traces={"sample_reinforce":[],"model_informed_exact_gradient":[]}
    def check(batch,p):
        if batch%args.checkpoint_every==0 or batch==args.updates:
            traces["sample_reinforce"].append(dict(update=batch,**metric(p)))
    sample.train(truth,synthesis,args.updates,args.batch_size,alpha,lam,
                 lr=args.learning_rate,seed=seed(5),checkpoint=check)
    for i in range(args.updates+1):
        # Exact quantile from the current policy's population loss distribution.
        r=exact_evaluate(exact,truth,synthesis,alpha,lam)
        if i%args.checkpoint_every==0 or i==args.updates:
            traces["model_informed_exact_gradient"].append(dict(update=i,**metric(exact)))
        if i<args.updates:
            exact.weights-=args.learning_rate*exact_gradient(exact,truth,synthesis,r["var_bps"],alpha,lam)/160.
    examples=oracle_examples(planner,truth)
    greedy,accuracy=imitate_oracle(imitation,examples)
    result=dict(kind="privileged_model_informed_diagnostic_not_rl_benchmark",
                config=vars(args),oracle_objective_bps=optimum,
                immediate_stop=metric(lambda s:Action.STOP),
                oracle=metric(planner),oracle_initial_actions=[
                    dict(exposure_bps=c.exposure_bps,half_life=c.half_life,
                         reliability=c.reliability,action=planner(State(c)).name)
                    for c in CONTEXTS],curves=traces,
                oracle_imitation=dict(visited_states=len(examples),
                    occupancy_weighted_greedy_accuracy=accuracy,
                    greedy=metric(greedy),stochastic=metric(imitation)))
    path=Path(args.output)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(dict(oracle=optimum,immediate_stop=result["immediate_stop"],
                          sample_final=traces["sample_reinforce"][-1],
                          exact_gradient_final=traces["model_informed_exact_gradient"][-1],
                          imitation=result["oracle_imitation"]),indent=2))
    return result

def cli():
    main()

if __name__=="__main__":
    cli()
