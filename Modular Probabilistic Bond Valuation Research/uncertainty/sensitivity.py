"""Global sensitivity: Sobol first-order and total indices (Saltelli/Jansen estimators), plus OAT tornado."""
from __future__ import annotations
from typing import Callable
import numpy as np


def sobol_indices(f: Callable[[np.ndarray], np.ndarray], bounds: np.ndarray, n: int, seed: int = 0) -> dict[str, np.ndarray]:
    """f maps (N,d)->(N,). Inputs independent uniform on bounds[(d,2)]. Saltelli(2010) S1, Jansen ST."""
    rng = np.random.default_rng(seed); d = len(bounds); lo, hi = bounds[:, 0], bounds[:, 1]
    A = lo + (hi - lo) * rng.random((n, d)); B = lo + (hi - lo) * rng.random((n, d))
    fA, fB = f(A), f(B); mu = np.mean(np.concatenate([fA, fB])); fA, fB = fA - mu, fB - mu   # centre: estimator noise otherwise scales with E[f]^2
    var = np.var(np.concatenate([fA, fB]), ddof=1)
    S1, ST = np.empty(d), np.empty(d)
    for i in range(d):
        ABi = A.copy(); ABi[:, i] = B[:, i]; fAB = f(ABi) - mu
        S1[i] = np.mean(fB * (fAB - fA)) / var
        ST[i] = 0.5 * np.mean((fA - fAB) ** 2) / var
    return {"S1": S1, "ST": ST, "var": var}


def tornado(f: Callable[[np.ndarray], float], base: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Return (d,3): value at low, value at high, swing, for one-at-a-time perturbation."""
    out = []
    for i in range(len(base)):
        a, b = base.copy(), base.copy(); a[i], b[i] = lo[i], hi[i]; fa, fb = f(a), f(b); out.append((fa, fb, abs(fb - fa)))
    return np.array(out)


def variance_decomposition_nested(sim_outer: Callable[[int], float], sim_inner: Callable[[int, int], np.ndarray],
                                  n_outer: int, n_inner: int) -> dict[str, float]:
    """Epistemic vs aleatoric split: Var(Y) = Var_theta(E[Y|theta]) + E_theta(Var[Y|theta]) (law of total variance).
    sim_inner(i, n_inner) returns path-level values given the i-th parameter draw."""
    means, vars_ = [], []
    for i in range(n_outer):
        y = sim_inner(i, n_inner); means.append(y.mean()); vars_.append(y.var(ddof=1))
    epi, ale = float(np.var(means, ddof=1)), float(np.mean(vars_))
    return {"epistemic_var": epi, "aleatoric_var": ale, "epistemic_share": epi / (epi + ale)}
