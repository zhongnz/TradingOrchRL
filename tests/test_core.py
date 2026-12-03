import math
import pytest
from tradingorchrl.core import (Action, Context, State, Model, Simulator, available,
                                features, pnl, terminal, DEADLINE)

def test_prerequisite_and_mask():
    env=Simulator()
    s=env.reset(1,Context(800,10,1),z=1)
    assert Action.VERIFY not in available(s)
    s,_,done,info=env.step(Action.PRIMARY)
    assert not done and not info["blocked"]
    assert Action.VERIFY in available(s)
    assert Action.PRIMARY not in available(s)

def test_blocked_actions_cannot_escape():
    env=Simulator()
    env.reset(2,Context(800,2,0),z=1)
    for i in range(DEADLINE):
        _,r,done,info=env.step(Action.VERIFY)
        assert info["blocked"]
        assert done==(i==DEADLINE-1)
    assert info["downside"]>0
    assert r < -1
    assert info["total_cost"]>0
    with pytest.raises(RuntimeError):
        env.step(Action.STOP)

def test_no_ground_truth_in_observation():
    e=Simulator()
    s0=e.reset(1,Context(800,10,1),z=0)
    s1=e.reset(1,Context(800,10,1),z=1)
    assert features(s0)==features(s1)
    assert all(0<=v<=1 for v in features(s1))

def test_costs_and_delay_are_separate():
    c=Context(800,2,1)
    assert pnl(c,1,1,0)>pnl(c,1,1,2)
    assert pnl(c,0,0,0)==pnl(c,0,0,8)
    e=Simulator()
    e.reset(1,c,z=1)
    total=0.
    for a in [Action.NEWS,Action.PRIMARY,Action.STOP]:
        _,r,done,info=e.step(a)
        total+=r
    assert done
    assert total==pytest.approx(-info["total_cost"]-info["regret"])

def test_regret_and_downside_are_different():
    s=State(Context(800,10,1))
    x=terminal(s,0,Model())
    assert x["regret"]>0 and x["downside"]==0

def test_reproducible():
    def run():
        e=Simulator()
        e.reset(123)
        e.step(Action.NEWS)
        return e.step(Action.STOP)
    assert run()==run()
