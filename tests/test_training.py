import numpy as np
from tradingorchrl.core import Model, State, CONTEXTS, available, features
from tradingorchrl.policies import LinearPolicy,run_episode

def test_training_smoke():
    m=Model()
    p=LinearPolicy(len(features(State(CONTEXTS[0]))),seed=1)
    history=p.train(m,m,batches=2,batch_size=32,alpha=.9,lam=.5,seed=2)
    assert len(history)==2
    assert np.isfinite(p.weights).all()
    assert np.any(p.weights!=0)
    assert p(State(CONTEXTS[0])) in available(State(CONTEXTS[0]))
    assert run_episode(p,3,m,m)["downside"]>=0

def test_gym_optional():
    import pytest
    gym=pytest.importorskip("gymnasium")
    from tradingorchrl.gym_env import TradingOrchEnv
    env=TradingOrchEnv()
    obs,info=env.reset(seed=1)
    assert env.observation_space.contains(obs)
    assert env.action_masks().any()
    obs,r,terminated,truncated,info=env.step(4)
    assert terminated and not truncated
    assert env.observation_space.contains(obs)
