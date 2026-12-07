"""Real lightweight REINFORCE in the original synthetic simulator.

Separate from the hybrid model and native executor. Training uses sampled
trajectories; evaluation enumerates the same stipulated population exactly.
No empirical learning, no market calibration, no success guarantee.
"""
from dataclasses import asdict
import math
import numpy as np
from ..core import Action,Model,State,CONTEXTS,features
from ..policies import LinearPolicy,fixed,heuristic,run_episode
from ..exact import exact_evaluate

def train(lam=.5,alpha=.95,updates=30,batch_size=128,seed=42):
    if not math.isfinite(lam) or lam<0 or not 0<alpha<1 or type(updates) is not int or not 1<=updates<=100 or type(batch_size) is not int or not 8<=batch_size<=512 or type(seed) is not int or seed<0:
        raise ValueError("invalid bounded simulation training settings")
    truth=Model()
    synthesis=truth # Shared stipulated likelihoods, not empirical estimates.
    streams=np.random.SeedSequence(seed).spawn(3)
    def child(i):
        return int(np.random.default_rng(streams[i]).integers(0,2**63-1))
    dim=len(features(State(CONTEXTS[0])))
    initial=LinearPolicy(dim,child(0))
    rn=LinearPolicy(dim,child(0));rs=LinearPolicy(dim,child(0))
    histories={}
    for name,p,l in (("risk_neutral_rl",rn,0.),("risk_sensitive_rl",rs,lam)):
        histories[name]=p.train(truth,synthesis,batches=updates,batch_size=batch_size,alpha=alpha,lam=l,lr=.02,seed=child(1))
    rows=[];probabilities=[];episodes={}
    for name,p in (("immediate_stop",lambda s:Action.STOP),("fixed",fixed),("heuristic",heuristic),
                   ("untrained",initial),("risk_neutral_rl",rn),("risk_sensitive_rl",rs)):
        r=exact_evaluate(p,truth,synthesis,alpha,lam)
        rows.append(dict(policy=name,**{k:r[k] for k in ("mean_cost_bps","mean_regret_bps","es_bps","objective_bps","mean_elapsed","expected_actions")}))
        if isinstance(p,LinearPolicy):
            for c in CONTEXTS:
                _,acts,probs=p.distribution(State(c))
                probabilities.append(dict(policy=name,**asdict(c),**{Action(a).name:float(w) for a,w in zip(acts,probs)}))
        episodes[name]=run_episode(p,child(2),truth,synthesis,
                                    action_rng=np.random.default_rng(child(0)) if isinstance(p,LinearPolicy) else None)
    return dict(kind="synthetic_reinforce_demo_v1",scenario=dict(alpha=alpha,lam=lam,updates=updates,batch_size=batch_size,seed=seed,
                    model=asdict(truth)),rows=rows,training=histories,initial_probabilities=probabilities,
                weights={"risk_neutral_rl":rn.weights.tolist(),"risk_sensitive_rl":rs.weights.tolist()},
                trajectories=episodes,
                note="Sampled REINFORCE; exact population evaluation in original synthetic model. Same stipulated synthesis and action masks, independent quantile and gradient samples, extra calibration episodes for RSRL. Not native deployment or evidence of financial performance.")
