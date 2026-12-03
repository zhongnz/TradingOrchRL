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


def test_training_rng_substreams_are_distinct_and_repeatable():
    from tradingorchrl.policies import training_streams
    streams = training_streams(44)
    draws = [tuple(r.integers(0,2**63-1,size=16)) for r in streams]
    assert len(set(draws)) == 4
    assert draws == [tuple(r.integers(0,2**63-1,size=16))
                     for r in training_streams(44)]
    # Consuming quantile-action noise must not change gradient-environment seeds.
    qenv,qact,genv,gact = training_streams(44)
    qact.random(1000)
    assert tuple(genv.integers(0,2**63-1,size=16)) == draws[2]


def test_training_does_not_consume_policy_default_rng():
    import copy
    m=Model()
    p=LinearPolicy(len(features(State(CONTEXTS[0]))),seed=44)
    initial=copy.deepcopy(p.rng.bit_generator.state)
    p.train(m,m,batches=2,batch_size=16,alpha=.9,lam=.5,seed=44)
    assert p.rng.bit_generator.state == initial


def test_evaluation_pairs_episode_noise_despite_variable_lengths(monkeypatch):
    import pytest
    import tradingorchrl.experiment as experiment
    m=Model()
    p=LinearPolicy(len(features(State(CONTEXTS[0]))),seed=44)
    starts=[]
    def fake_run(policy,seed,model,synthesis,*,action_rng=None):
        starts.append(float(action_rng.random()))
        # Clean and stressed trajectories consume different amounts of randomness.
        action_rng.random(1 if model is m else 9)
        return {"seed":seed}
    monkeypatch.setattr(experiment,"run_episode",fake_run)
    seeds=np.arange(500)
    with pytest.raises(ValueError):
        experiment.evaluate(p,seeds,m,m)
    experiment.evaluate(p,seeds,m,m,action_seed=44)
    clean=starts.copy()
    starts.clear()
    stress=Model(m.prior,((.30,.45),*m.accuracy[1:]))
    experiment.evaluate(p,seeds,stress,m,action_seed=44)
    assert starts==clean
    assert len(set(starts))==500


def test_real_stochastic_evaluation_reproducible():
    from tradingorchrl.experiment import evaluate
    m=Model()
    p=LinearPolicy(len(features(State(CONTEXTS[0]))),seed=1)
    seeds=np.arange(40)
    assert evaluate(p,seeds,m,m,action_seed=44)==evaluate(p,seeds,m,m,action_seed=44)
