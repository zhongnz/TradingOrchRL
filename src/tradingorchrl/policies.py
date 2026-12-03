"""Simple competing orchestration policies and a learned masked policy."""
import numpy as np
from .core import Action, available, features, Simulator
from .risk import ru_penalty

def fixed(s):
    for a in (Action.NEWS,Action.PRIMARY,Action.VERIFY,Action.STRESS):
        if a in available(s):
            return a
    return Action.STOP

def heuristic(s, exposure=200, deadline=4):
    valid = available(s)
    if Action.NEWS in valid:
        return Action.NEWS
    if s.signals[Action.NEWS]==1 or s.context.exposure_bps>=exposure:
        if Action.PRIMARY in valid:
            return Action.PRIMARY
        if Action.VERIFY in valid and s.context.half_life>=deadline:
            return Action.VERIFY
    return Action.STOP

def run_episode(policy, seed, model, synthesis):
    env = Simulator(model,synthesis)
    s = env.reset(seed)
    while not env.finished:
        s,_,_,info = env.step(policy(s))
    return info

class LinearPolicy:
    """Masked softmax policy; full-trajectory REINFORCE, not PPO."""
    def __init__(self, dim, seed=0):
        self.weights = np.zeros((len(Action),dim+1))
        self.rng = np.random.default_rng(seed)

    def distribution(self,s):
        x = np.array((*features(s),1.))
        valid = np.array(available(s),dtype=int)
        logits = self.weights[valid]@x
        p = np.exp(logits-logits.max())
        return x,valid,p/p.sum()

    def __call__(self,s):
        _,valid,p = self.distribution(s)
        return Action(self.rng.choice(valid,p=p))

    def train(self, model, synthesis, batches=30, batch_size=256,
              alpha=.95, lam=0., lr=.02, seed=0):
        if batches < 1 or batch_size < 2 or not 0 < alpha < 1 or lam < 0:
            raise ValueError("invalid training configuration")
        env = Simulator(model,synthesis)
        rng = np.random.default_rng(seed)
        history = []
        self.eta = 0.
        for _ in range(batches):
            # Estimate the global threshold from independent on-policy episodes.
            # Keep it fixed for the subsequent score-function update.
            if lam:
                calibration = [run_episode(self,int(rng.integers(0,2**31)),model,synthesis)["downside"]
                               for _ in range(batch_size)]
                self.eta = float(np.quantile(calibration,alpha,method="inverted_cdf"))
            eta = self.eta
            records = []
            for _ in range(batch_size):
                s = env.reset(int(rng.integers(0,2**31)))
                grad = np.zeros_like(self.weights)
                while not env.finished:
                    x,valid,p = self.distribution(s)
                    a = int(self.rng.choice(valid,p=p))
                    grad[valid] -= p[:,None]*x
                    grad[a] += x
                    s,_,_,info = env.step(a)
                records.append((grad,info))
            costs = np.array([r["total_cost"]+r["regret"]+ru_penalty(r["downside"],eta,alpha,lam)
                              for _,r in records])
            # Leave-one-out baseline avoids using a trajectory's own cost as baseline.
            baseline = (costs.sum()-costs)/(batch_size-1)
            # Fixed monetary scale retains relative economic weights.
            gradient = sum(g*(v-b)/160. for (g,_),v,b in zip(records,costs,baseline))/batch_size
            self.weights -= lr*gradient
            history.append(dict(eta=eta,mean_transformed_cost=float(costs.mean())))
        return history
