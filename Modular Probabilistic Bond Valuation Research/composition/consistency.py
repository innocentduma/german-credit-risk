"""Cross-module consistency: marginal consistency, parameter sharing, moment matching, probabilistic soft constraints."""
from __future__ import annotations
import numpy as np
from scipy.stats import ks_2samp
from scipy.special import logit, expit


def marginal_consistency(a: np.ndarray, b: np.ndarray, alpha: float = 0.01) -> dict:
    """Two modules that claim the same marginal (e.g. PD from hazard module vs structural module) are compared by KS."""
    st, pv = ks_2samp(a, b); return {"ks": float(st), "p_value": float(pv), "consistent": bool(pv > alpha)}


def moment_match(draws: np.ndarray, target_mean: float, target_sd: float | None = None, log_space: bool = False) -> np.ndarray:
    """Affine rescaling (in log space if requested) so draws reproduce target moments while keeping rank-dependence."""
    x = np.log(draws) if log_space else draws.copy()
    z = (x - x.mean()) / (x.std(ddof=0) if x.std() > 0 else 1.0)
    tm = np.log(target_mean) if log_space else target_mean
    out = tm + (z * target_sd if target_sd is not None else z * x.std())
    return np.exp(out) if log_space else out


def log_linear_pool(p1: np.ndarray, p2: np.ndarray, w: float = 0.5) -> np.ndarray:
    """Reconcile two PD estimates for the same event: logit(p) = w logit p1 + (1-w) logit p2 (paired draws)."""
    return expit(w * logit(np.clip(p1, 1e-9, 1 - 1e-9)) + (1 - w) * logit(np.clip(p2, 1e-9, 1 - 1e-9)))


def soft_constraint_logweight(value: np.ndarray, target: float, tol: float) -> np.ndarray:
    """Probabilistic soft constraint: log-weight -0.5((value-target)/tol)^2; use for importance reweighting of joint draws."""
    return -0.5 * ((value - target) / tol) ** 2


def reweight(draws: np.ndarray, logw: np.ndarray) -> tuple[np.ndarray, float]:
    """Self-normalised importance weights and effective sample size (ESS); warn if ESS collapses."""
    w = np.exp(logw - logw.max()); w /= w.sum(); return w, float(1 / np.sum(w**2))


def weighted_quantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    i = np.argsort(x); c = np.cumsum(w[i]); return float(x[i][np.searchsorted(c, q)])


def pd_physical_to_risk_neutral(pd_p: np.ndarray, horizon: float, risk_premium_ratio: np.ndarray | float) -> np.ndarray:
    """Q-hazard = P-hazard * pi, with pi >= 1 the (empirically >1) ratio of risk-neutral to physical intensity.
    pi must be estimated from traded prices; it is NOT identified by default data alone."""
    lam_p = -np.log1p(-np.asarray(pd_p, float)) / horizon
    return lam_p * risk_premium_ratio
