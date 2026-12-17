"""Rate-path simulation and Bayesian calibration helpers (see inference.bayesian_models for PyMC)."""
from __future__ import annotations
import numpy as np
from .affine import Vasicek


def simulate_vasicek_paths(m: Vasicek, r0: float, horizon: float, steps_per_year: int, n_paths: int,
                           seed: int, antithetic: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """P-measure paths via exact discretisation. Returns (times, r[n_paths, n_steps+1]). Reproducible given seed."""
    rng = np.random.default_rng(seed)
    n = int(round(horizon * steps_per_year)); dt = 1 / steps_per_year
    half = n_paths // 2 if antithetic else n_paths
    z = rng.standard_normal((half, n))
    if antithetic: z = np.vstack([z, -z])
    r = np.empty((z.shape[0], n + 1)); r[:, 0] = r0
    for t in range(n): r[:, t + 1] = m.exact_step(r[:, t], dt, z[:, t])
    return np.arange(n + 1) * dt, r


def mc_discount_factor(r_paths: np.ndarray, dt: float) -> np.ndarray:
    """Pathwise stochastic discount factor exp(-int r) via trapezoid rule, shape (n_paths, n_steps+1)."""
    inc = 0.5 * (r_paths[:, 1:] + r_paths[:, :-1]) * dt
    return np.exp(-np.hstack([np.zeros((r_paths.shape[0], 1)), np.cumsum(inc, axis=1)]))


def ols_vasicek_ar1(r: np.ndarray, dt: float) -> dict[str, float]:
    """Conditional-MLE of Vasicek from AR(1): r_{t+1} = a + b r_t + e. Note the small-sample bias of kappa."""
    x, y = r[:-1], r[1:]; X = np.column_stack([np.ones_like(x), x])
    (a, b), *_ = np.linalg.lstsq(X, y, rcond=None); res = y - X @ np.array([a, b])
    s2 = res.var(ddof=2); kappa = -np.log(b) / dt; theta = a / (1 - b)
    sigma = np.sqrt(s2 * 2 * kappa / (1 - b**2))
    return {"kappa": float(kappa), "theta": float(theta), "sigma": float(sigma)}
