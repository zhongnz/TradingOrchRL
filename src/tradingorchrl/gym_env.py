"""Optional Gymnasium adapter; economic deadline is terminal, not truncation."""
import gymnasium as gym
import numpy as np
from .core import Simulator, Action, State, CONTEXTS, features, available
from .risk import ru_penalty

class TradingOrchEnv(gym.Env):
    def __init__(self, simulator=None, alpha=.95, lam=0., eta=0.):
        self.sim = simulator or Simulator()
        self.alpha,self.lam,self.eta = alpha,lam,eta
        self.action_space = gym.spaces.Discrete(len(Action))
        self.observation_space = gym.spaces.Box(0.,1.,shape=(len(features(State(CONTEXTS[0]))),),dtype=np.float32)

    def _obs(self):
        return np.asarray(features(self.sim.state),dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.sim.reset(int(self.np_random.integers(0,2**31)))
        return self._obs(),{}

    def action_masks(self):
        valid = available(self.sim.state)
        return np.array([a in valid for a in Action],dtype=bool)

    def step(self, action):
        _,reward,done,info = self.sim.step(action)
        if done:
            reward -= ru_penalty(info["downside"],self.eta,self.alpha,self.lam)
        return self._obs(),float(reward),done,False,info
