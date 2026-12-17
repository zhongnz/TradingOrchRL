"""CPU-only issuer-grouped, out-of-fold release decisions."""
from itertools import product

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from collect import require


def design(train, held):
    """Fit on the training fold only; a constant column stays zero even on new issuers."""
    mu, sd = train.mean(axis=0), train.std(axis=0)

    def transform(x):
        z = np.divide(x - mu, sd, out=np.zeros_like(x, dtype=float), where=sd > 0)
        return np.column_stack((z, np.ones(len(x))))

    return transform(train), transform(held), mu, sd


def objective(theta, x, loss, beta, tau):
    """Cost relative to accepting all, or supervised log loss when tau is None."""
    z = x @ theta
    p = expit(z)
    if tau is None:
        values, derivative = np.logaddexp(0, z) - loss*z, p-loss
    else:
        values, derivative = p*(tau-loss), p*(1-p)*(tau-loss)
    grad = x.T @ derivative / len(x)
    grad[:-1] += 2*beta*theta[:-1]
    return values.mean() + beta*(theta[:-1] @ theta[:-1]), grad


def gradient(x, y, spec, tau=None):
    bound = spec["bound"]
    fit = minimize(objective, np.zeros(x.shape[1]), args=(x, y, spec["beta"], tau),
                   method="L-BFGS-B", jac=True, bounds=[(-bound, bound)] * x.shape[1])
    require(fit.success, f"Optimization failed: {fit.message}")
    return fit.x


def batch_loss(pop, x, loss, spec, tau):
    return (expit(pop @ x.T) * (tau - loss)).mean(axis=1) + spec["beta"] * (
        pop[:, :-1] ** 2).sum(axis=1)


def evolve(x, y, spec, tau, fold):
    rng = np.random.default_rng(spec["seed"] + fold)
    n, elite, bound = spec["population"], spec["elite"], spec["bound"]
    pop = rng.uniform(-bound, bound, size=(n, x.shape[1]))
    pop[0] = 0
    for _ in range(spec["generations"]):
        best = pop[np.argsort(batch_loss(pop, x, y, spec, tau), kind="stable")[:elite]]
        children = best[rng.integers(elite, size=n-elite)]
        children += rng.normal(0, spec["mutation"], children.shape)
        pop = np.vstack((best, children.clip(-bound, bound)))
    return pop[batch_loss(pop, x, y, spec, tau).argmin()]


def numerical(states, losses, folds, delivered, spec):
    """Return held-out decisions, and an audit trail of each fit."""
    grid = np.array(list(product(spec["grid"], repeat=5)), dtype=float)
    actions = {(tau, policy): np.ones(len(states), dtype=int)
               for tau in spec["tau"] for policy in ("P5", "P6", "P7", "P9")}
    fits = []
    for fold in spec["folds"]:
        train = (folds != fold) & delivered
        test = (folds == fold) & delivered
        y = losses[train]
        if not len(y):
            continue  # all actions initialized to withhold
        x, held, mu, sd = design(states[train], states[test])
        lr = gradient(x, y, spec)
        for tau in spec["tau"]:
            weights = {
                "P5": gradient(x, y, spec, tau),
                "P6": evolve(x, y, spec, tau, fold),
                "P7": grid[batch_loss(grid, x, y, spec, tau).argmin()],
                "P9": lr,
            }
            for policy, theta in weights.items():
                probability = expit(held @ theta)
                actions[tau, policy][test] = probability > (tau if policy == "P9" else 0.5)
                fits.append(dict(fold=fold, tau=tau, policy=policy, n=len(y), errors=int(y.sum()),
                                 mean=mu.tolist(), sd=sd.tolist(), theta=theta.tolist()))
    return actions, fits
