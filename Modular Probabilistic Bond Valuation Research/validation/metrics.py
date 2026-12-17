"""Discrimination, calibration, scoring rules."""
from __future__ import annotations
import numpy as np
from scipy.stats import norm, chi2, ks_2samp
from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score, log_loss


def discrimination(y, p) -> dict[str, float]:
    y, p = np.asarray(y), np.asarray(p); auc = roc_auc_score(y, p)
    ks = ks_2samp(p[y == 1], p[y == 0]).statistic
    return {"AUC": float(auc), "Gini": float(2 * auc - 1), "KS": float(ks), "AP": float(average_precision_score(y, p)),
            "Brier": float(brier_score_loss(y, p)), "LogLoss": float(log_loss(y, np.clip(p, 1e-9, 1 - 1e-9)))}


def spiegelhalter_z(y, p) -> dict[str, float]:
    """H0: probabilities are calibrated. Z = sum (y-p)(1-2p) / sqrt(sum (1-2p)^2 p (1-p))."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    z = np.sum((y - p) * (1 - 2 * p)) / np.sqrt(np.sum((1 - 2 * p) ** 2 * p * (1 - p)))
    return {"Z": float(z), "p_two_sided": float(2 * norm.sf(abs(z)))}


def hosmer_lemeshow(y, p, groups: int = 10) -> dict[str, float]:
    y, p = np.asarray(y, float), np.asarray(p, float); q = np.quantile(p, np.linspace(0, 1, groups + 1)); q[-1] += 1e-12
    g = np.clip(np.digitize(p, q[1:-1]), 0, groups - 1); stat = 0.0
    for k in range(groups):
        m = g == k
        if not m.any(): continue
        o, e, n = y[m].sum(), p[m].sum(), m.sum(); stat += (o - e) ** 2 / (e * (1 - e / n) + 1e-12)
    return {"HL": float(stat), "dof": groups - 2, "p_value": float(chi2.sf(stat, groups - 2))}


def reliability_table(y, p, bins: int = 10) -> "pd.DataFrame":
    import pandas as pd
    y, p = np.asarray(y, float), np.asarray(p, float); q = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    g = np.clip(np.digitize(p, q[1:-1]), 0, len(q) - 2)
    return pd.DataFrame({"bin": g, "p_mean": p, "y": y}).groupby("bin").agg(n=("y", "size"), p_mean=("p_mean", "mean"), obs=("y", "mean"))


def crps_samples(samples: np.ndarray, y: np.ndarray) -> np.ndarray:
    """CRPS(F, y) = E|X-y| - 0.5 E|X-X'|, samples shape (n_draws, n_obs). Energy-form estimator (O(n log n) via sorting)."""
    s = np.sort(samples, axis=0); n = s.shape[0]
    term1 = np.mean(np.abs(s - y[None, :]), axis=0)
    i = np.arange(1, n + 1)[:, None]; term2 = np.sum((2 * i - n - 1) * s, axis=0) / (n * n)
    return term1 - term2


def interval_coverage(samples: np.ndarray, y: np.ndarray, level: float = 0.9) -> float:
    lo, hi = np.quantile(samples, [(1 - level) / 2, 1 - (1 - level) / 2], axis=0); return float(np.mean((y >= lo) & (y <= hi)))


def mae(pred: np.ndarray, y: np.ndarray) -> float: return float(np.mean(np.abs(pred - y)))
