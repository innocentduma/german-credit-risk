"""Reduced-form credit: hazard/survival algebra, discrete-time hazard regression, defaultable ZCB pricing."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class PiecewiseHazard:
    """lambda(t) = lam[j] on [knots[j], knots[j+1]); knots[0]=0, last interval extends to infinity."""
    knots: np.ndarray; lam: np.ndarray

    def cum_hazard(self, t: ArrayLike) -> np.ndarray:
        t = np.atleast_1d(np.asarray(t, float)); k = np.append(self.knots, np.inf)
        seg = np.clip(t[:, None], k[:-1][None, :], k[1:][None, :]) - k[:-1][None, :]
        return (seg * self.lam[None, :]).sum(1)

    def survival(self, t): return np.exp(-self.cum_hazard(t))
    def pd_cum(self, t): return 1 - self.survival(t)
    def density(self, t):
        t = np.atleast_1d(np.asarray(t, float)); j = np.clip(np.searchsorted(self.knots, t, side="right") - 1, 0, len(self.lam) - 1)
        return self.lam[j] * self.survival(t)

    def sample_default_time(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Inverse transform: tau = H^{-1}(E), E~Exp(1)."""
        E = rng.exponential(size=n)
        cum = np.concatenate([[0.0], np.cumsum(self.lam[:-1] * np.diff(self.knots))])
        j = np.clip(np.searchsorted(cum, E, side="right") - 1, 0, len(self.lam) - 1)
        return self.knots[j] + (E - cum[j]) / self.lam[j]


def annual_pd_to_hazard(pd_annual: ArrayLike) -> np.ndarray:
    return -np.log1p(-np.asarray(pd_annual, float))


def hazard_to_annual_pd(lam: ArrayLike) -> np.ndarray:
    return -np.expm1(-np.asarray(lam, float))


def risky_zcb_price(df_rf: ArrayLike, surv: ArrayLike, recovery: float, rec_timing: str = "face",
                    hazard: ArrayLike | None = None, dt: float | None = None) -> np.ndarray:
    """Defaultable zero-coupon bond under independence of rates and default (deterministic curves).

    'RFV' (face, paid at maturity):    P = D(T)[ S(T) + R (1 - S(T)) ]
    'RT'  (treasury, fractional):      same as RFV when D(T) used for recovery cash flow (R*D(T) of face at T)
    'RMV' (market value, Duffie-Singleton): P = D(T) exp(-int (1-R) lambda) -> needs `hazard` on grid and dt.
    """
    D, S = np.asarray(df_rf, float), np.asarray(surv, float)
    if rec_timing in ("face", "RFV", "RT"):
        return D * (S + recovery * (1 - S))
    if rec_timing == "RMV":
        if hazard is None or dt is None: raise ValueError("RMV needs hazard grid and dt")
        return D * np.exp(-(1 - recovery) * np.asarray(hazard, float).sum(-1) * dt)
    raise ValueError(rec_timing)


def credit_spread_triangle(pd_annual: float, lgd: float) -> float:
    """First-order spread ~ hazard * LGD (credit triangle). Exact for flat hazard & RMV in the limit dt->0."""
    return float(annual_pd_to_hazard(pd_annual) * lgd)


def cds_par_spread(discount: np.ndarray, surv: np.ndarray, times: np.ndarray, recovery: float, freq: int = 4) -> float:
    """Par CDS spread with discrete premium leg (accrual-on-default via mid-period approximation).

    `times`, `discount`, `surv` are on the premium payment grid (times[0] > 0)."""
    dt = np.diff(np.concatenate([[0.0], times])); S_prev = np.concatenate([[1.0], surv[:-1]])
    default_prob = S_prev - surv
    premium = np.sum(dt * discount * (surv + 0.5 * default_prob))
    protection = (1 - recovery) * np.sum(discount * default_prob)  # loss paid at end of period of default
    return float(protection / premium)


def fit_discrete_hazard_logit(df: pd.DataFrame, features: list[str], event: str = "default_flag_next_12m", penalty: float = 1.0):
    """Frequentist baseline: person-period logistic regression with L2 penalty (sklearn)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1 / penalty, max_iter=1000))
    m.fit(df[features], df[event]); return m
