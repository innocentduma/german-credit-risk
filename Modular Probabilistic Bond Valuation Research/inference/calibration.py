"""Post-hoc calibration: Platt and isotonic; prior-shift (base-rate) correction for case-control samples."""
from __future__ import annotations
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from scipy.special import logit, expit


def prior_shift(p_sample: np.ndarray, pi_sample: float, pi_pop: float) -> np.ndarray:
    """Bayes correction for case-control sampling: logit p_pop = logit p_sample + log[(pi_pop/(1-pi_pop)) / (pi_s/(1-pi_s))]."""
    return expit(logit(np.clip(p_sample, 1e-12, 1 - 1e-12)) + np.log(pi_pop / (1 - pi_pop)) - np.log(pi_sample / (1 - pi_sample)))


def fit_platt(p: np.ndarray, y: np.ndarray):
    m = LogisticRegression(C=1e6).fit(logit(np.clip(p, 1e-9, 1 - 1e-9)).reshape(-1, 1), y)
    return lambda q: m.predict_proba(logit(np.clip(q, 1e-9, 1 - 1e-9)).reshape(-1, 1))[:, 1]


def fit_isotonic(p: np.ndarray, y: np.ndarray):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y); return iso.predict


def calibration_slope_intercept(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    m = LogisticRegression(C=1e6).fit(logit(np.clip(p, 1e-9, 1 - 1e-9)).reshape(-1, 1), y); return float(m.coef_[0, 0]), float(m.intercept_[0])
