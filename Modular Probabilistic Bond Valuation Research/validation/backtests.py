"""Out-of-time splits (no look-ahead) and coverage/traffic-light backtests."""
from __future__ import annotations
import numpy as np, pandas as pd
from scipy.stats import binom, chi2


def out_of_time_split(df: pd.DataFrame, date_col: str, train_end: str, val_end: str):
    d = pd.to_datetime(df[date_col]); te, ve = pd.Timestamp(train_end), pd.Timestamp(val_end)
    return df[d <= te], df[(d > te) & (d <= ve)], df[d > ve]


def purge_by_issuer(train: pd.DataFrame, test: pd.DataFrame, issuer_col: str = "issuer_id") -> pd.DataFrame:
    """Drop test issuers appearing in train when the target is issuer-persistent (default is absorbing)."""
    return test[~test[issuer_col].isin(set(train[issuer_col]))]


def binomial_backtest(n_obs: int, n_def: int, p_model: float) -> dict[str, float]:
    """One-sided binomial test of under-prediction (observed defaults > model) and traffic light."""
    p_val = float(binom.sf(n_def - 1, n_obs, p_model)); light = "green" if p_val > 0.05 else ("yellow" if p_val > 0.01 else "red")
    return {"p_value_underpredicted": p_val, "light": light}


def kupiec_pof(n: int, x: int, p: float) -> dict[str, float]:
    """Kupiec proportion-of-failures LR test for VaR/PD exceedance counts."""
    ph = x / n
    ll = lambda q: (n - x) * np.log(1 - q + 1e-300) + x * np.log(q + 1e-300)
    lr = -2 * (ll(p) - ll(ph)); return {"LR": float(lr), "p_value": float(chi2.sf(lr, 1))}
