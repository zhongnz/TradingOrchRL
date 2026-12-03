"""Finite, partially observed corporate-event investigation model.

All money is in basis points of a common fund NAV. The terminal decision is
a hypothetical hedge/no-hedge decision, not an executable trade.
"""
from dataclasses import dataclass, replace
from enum import IntEnum
from itertools import product
import math
import random

class Action(IntEnum):
    NEWS = 0
    PRIMARY = 1
    VERIFY = 2
    STRESS = 3
    STOP = 4
    ESCALATE = 5

DURATION = (1, 2, 2, 2, 0, 3)
COST = (.002, .004, .015, .020, 0., .050)
DEADLINE = 8
BLOCK_COST = .005
MISSING = -1

@dataclass(frozen=True)
class Context:
    exposure_bps: int
    half_life: int
    reliability: int

    @property
    def shock(self):
        return self.exposure_bps * .20

CONTEXTS = tuple(Context(*v) for v in product((50, 800), (2, 10), (0, 1)))

@dataclass(frozen=True)
class State:
    context: Context
    signals: tuple = (-1, -1, -1, -1, -1, -1)
    elapsed: int = 0

@dataclass(frozen=True)
class Model:
    prior: float = .25
    # Symmetric accuracy, low/high reliability columns; hypothetical.
    accuracy: tuple = ((.55,.75),(.78,.88),(.91,.96),(.85,.92),(.5,.5),(.97,.97))

    def positive(self, context, action, z):
        p = self.accuracy[int(action)][context.reliability]
        return p if z else 1-p

    def posterior(self, s):
        p1, p0 = self.prior, 1-self.prior
        for i, v in enumerate(s.signals):
            if v == MISSING:
                continue
            a = self.positive(s.context, i, 1)
            b = self.positive(s.context, i, 0)
            p1 *= a if v else 1-a
            p0 *= b if v else 1-b
        return p1/(p1+p0)

def available(s):
    if s.elapsed >= DEADLINE:
        return (Action.STOP,)
    out = [Action.STOP]
    for a in (Action.NEWS, Action.PRIMARY, Action.VERIFY, Action.STRESS, Action.ESCALATE):
        if s.elapsed + DURATION[a] > DEADLINE or s.signals[a] != MISSING:
            continue
        if a == Action.VERIFY and s.signals[Action.PRIMARY] == MISSING:
            continue
        if a == Action.STRESS and s.signals[Action.PRIMARY] == MISSING:
            continue
        out.append(a)
    return tuple(sorted(out))

def next_state(s, a, signal):
    values = list(s.signals)
    values[a] = signal
    return replace(s, signals=tuple(values), elapsed=s.elapsed+DURATION[a])

def pnl(context, z, hedge, elapsed):
    m = context.shock
    recoverable = math.pow(.5, elapsed/context.half_life)
    # Benign event earns a small pre-existing positive position return.
    return (-m if z else .15*m) + (hedge*m*recoverable if z else 0) - hedge*.12*m

def terminal(s, z, synthesis):
    # Same fixed, missing-data-aware decision rule for every policy.
    p = synthesis.posterior(s)
    hedge = int(p * math.pow(.5, s.elapsed/s.context.half_life) > .12)
    realised = pnl(s.context, z, hedge, s.elapsed)
    # Feasible full-information, time-zero diagnostic reference.
    reference = max(pnl(s.context,z,d,0) for d in (0,1))
    return dict(regret=max(0., reference-realised), downside=max(0.,-realised),
                pnl=realised, hedge=hedge)

def outcomes(s, a, model):
    """Observation transition law, not the realised latent state."""
    p = model.posterior(s)
    q = p*model.positive(s.context,a,1)+(1-p)*model.positive(s.context,a,0)
    return ((1-q,next_state(s,a,0)),(q,next_state(s,a,1)))

def done_after(a,s):
    return a in (Action.STOP, Action.ESCALATE) or s.elapsed >= DEADLINE

class Simulator:
    def __init__(self, model=Model(), synthesis=Model()):
        self.model, self.synthesis = model, synthesis
        self.reset(0)

    def reset(self, seed, context=None, z=None):
        self.rng = random.Random(seed)
        self.state = State(context or self.rng.choice(CONTEXTS))
        self._z = int(self.rng.random() < self.model.prior) if z is None else int(z)
        # Common random numbers across policies for each potential worker.
        self._uniforms = tuple(self.rng.random() for _ in Action)
        self.cost = 0.
        self.finished = False
        self.trace = []
        return self.state

    def step(self, action):
        if self.finished:
            raise RuntimeError("episode already ended")
        a = Action(action)
        before = self.state
        blocked = a not in available(self.state)
        if blocked:
            cost = BLOCK_COST
            self.state = replace(self.state, elapsed=self.state.elapsed+1)
            done = self.state.elapsed >= DEADLINE
        elif a == Action.STOP:
            cost, done = 0., True
        else:
            cost = COST[a]
            signal = int(self._uniforms[a] < self.model.positive(self.state.context,a,self._z))
            self.state = next_state(self.state,a,signal)
            done = done_after(a,self.state)
        self.cost += cost
        self.finished = done
        self.trace.append(dict(action=a.name,blocked=blocked,cost=cost,elapsed=self.state.elapsed,
                               signals_before=before.signals,signals_after=self.state.signals,
                               elapsed_before=before.elapsed))
        info = dict(blocked=blocked,cost=cost)
        reward = -cost
        if done:
            info.update(terminal(self.state,self._z,self.synthesis))
            info["total_cost"] = self.cost
            reward -= info["regret"]
        return self.state,reward,done,info

def features(s):
    """No hidden labels, future data, or self-reported confidence."""
    c = s.context
    # Explicit missingness; one channel cannot be confused with a negative result.
    encoded = [v for i in (0,1,2,3,5) for v in (float(s.signals[i]!=MISSING),float(s.signals[i]==1))]
    observed = [v for v in s.signals if v != MISSING]
    verified = s.signals[Action.VERIFY] != MISSING
    return (c.exposure_bps/800., c.half_life/10., float(c.reliability),
            s.elapsed/DEADLINE, len(observed)/5.,
            float(verified), float(0 in observed and 1 in observed),
            c.shock/160. if observed and not verified else 0.,
            float(not observed), *encoded)
