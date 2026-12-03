"""Empirical Expected Shortfall with correct fractional mass at the quantile."""
import math
import numpy as np

def expected_shortfall(losses, alpha=.95):
    x = np.asarray(losses,dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all() or not 0 < alpha < 1:
        raise ValueError("finite nonempty vector and 0 < alpha < 1 required")
    x = np.sort(x)[::-1]
    mass = (1-alpha)*len(x)
    n = min(len(x), math.floor(mass))
    remainder = mass-n
    return float((x[:n].sum() + (remainder*x[n] if n < len(x) else 0))/mass)

def ru_penalty(loss, eta, alpha, lam):
    if not 0 < alpha < 1 or lam < 0:
        raise ValueError("invalid risk parameters")
    return lam*max(0.,loss-eta)/(1-alpha)

def objective(rows, alpha=.95, lam=0.):
    if not rows:
        raise ValueError("empty episode set")
    return float(np.mean([r["total_cost"]+r["regret"] for r in rows])
                 +lam*expected_shortfall([r["downside"] for r in rows],alpha))
