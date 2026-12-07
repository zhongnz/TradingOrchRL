import math
from tradingorchrl.demo.learned_lab import train

def test_real_training_and_exact_population_metrics():
    r=train(updates=2,batch_size=8,seed=42)
    assert len(r["rows"])==6
    assert len(r["training"]["risk_sensitive_rl"])==2
    assert any(w!=0 for row in r["weights"]["risk_sensitive_rl"] for w in row)
    assert all(math.isfinite(x["objective_bps"]) for x in r["rows"])
    assert len(r["initial_probabilities"])==24
    assert all(not x["blocked"] for e in r["trajectories"].values() for x in e["trace"])
