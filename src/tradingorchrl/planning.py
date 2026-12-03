"""Fixed-threshold myopic and exact information-state planning."""
from functools import lru_cache
from .core import (Action, State, CONTEXTS, COST, available, terminal,
                   outcomes, done_after)
from .risk import ru_penalty

class Planner:
    def __init__(self, model, synthesis, eta=0., alpha=.95, lam=0., myopic=False):
        self.model, self.synthesis = model, synthesis
        self.eta,self.alpha,self.lam,self.myopic = eta,alpha,lam,myopic
        # Per-instance caches: threshold sweeps must not retain obsolete planners.
        self.value = lru_cache(None)(self._value)
        self.stop_cost = lru_cache(None)(self._stop_cost)

    def _stop_cost(self,s):
        p = self.model.posterior(s)
        total = 0.
        for z,w in ((0,1-p),(1,p)):
            t = terminal(s,z,self.synthesis)
            total += w*(t["regret"]+ru_penalty(t["downside"],self.eta,self.alpha,self.lam))
        return total

    def q(self,s,a):
        if a == Action.STOP:
            return self.stop_cost(s)
        return COST[a] + sum(w*(self.stop_cost(n) if self.myopic or done_after(a,n)
                                else self.value(n)[0])
                             for w,n in outcomes(s,a,self.model))

    def _value(self,s):
        return min((self.q(s,a),a) for a in available(s))

    def __call__(self,s):
        return self.value(s)[1]

    def population_cost(self):
        return self.lam*self.eta + sum(self.value(State(c))[0] for c in CONTEXTS)/len(CONTEXTS)

def loss_support(model,synthesis):
    seen = set()
    losses = set()
    def visit(s):
        if s in seen:
            return
        seen.add(s)
        for z in (0,1):
            losses.add(terminal(s,z,synthesis)["downside"])
        for a in available(s):
            if a == Action.STOP:
                continue
            for _,n in outcomes(s,a,model):
                if done_after(a,n):
                    for z in (0,1):
                        losses.add(terminal(n,z,synthesis)["downside"])
                else:
                    visit(n)
    for c in CONTEXTS:
        visit(State(c))
    return sorted(losses)

def oracle(model,synthesis,alpha=.95,lam=0.):
    candidates = [0.] if lam==0 else loss_support(model,synthesis)
    best = None
    for eta in candidates:
        p = Planner(model,synthesis,eta,alpha,lam)
        value = p.population_cost()
        if best is None or value < best[0]:
            best = (value,p)
    return best
