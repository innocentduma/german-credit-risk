"""Out-of-time splits (no look-ahead) and coverage/traffic-light backtests."""
from __future__ import annotations
import numpy as np, pandas as pd
from scipy.stats import binom, chi2


def out_of_time_split(df: pd.DataFrame, date_col: str, train_end: str, val_end: str):
    d = pd.to_datetime(df[date_col]); te, ve = pd.Timestamp(train_end), pd.Timestamp(val_end)
    return df[d <= te], df[(d > te) & (d <= ve)], df[d > ve]


def label_forward_defaults(
    observations: pd.DataFrame,
    defaults: pd.DataFrame,
    horizon_months: int = 12,
    followup_end: str | pd.Timestamp | None = None,
    issuer_col: str = "issuer_id",
    obs_date_col: str = "obs_date",
    default_date_col: str = "default_date",
    censor_date_col: str = "censor_date",
) -> pd.DataFrame:
    """Label defaults over a calendar horizon; incomplete non-default follow-up stays missing."""
    if horizon_months <= 0:
        raise ValueError("horizon_months must be positive")
    for frame, required, name in (
        (observations, (issuer_col, obs_date_col), "observations"),
        (defaults, (issuer_col, default_date_col), "defaults"),
    ):
        missing = [column for column in required if column not in frame]
        if missing:
            raise KeyError(f"{name} missing required columns {missing}")

    obs_dates = pd.to_datetime(observations[obs_date_col], errors="coerce")
    event_dates = pd.to_datetime(defaults[default_date_col], errors="coerce")
    if obs_dates.isna().any() or event_dates.isna().any():
        raise ValueError("observation and default dates must be valid and non-null")

    if followup_end is not None:
        followup = pd.Series(pd.Timestamp(followup_end), index=observations.index)
    elif censor_date_col in observations:
        followup = pd.to_datetime(observations[censor_date_col], errors="coerce")
    else:
        raise ValueError("provide followup_end or a per-row censor_date column")

    first_default = defaults.assign(_event_date=event_dates).groupby(issuer_col)["_event_date"].min()
    event = observations[issuer_col].map(first_default)
    horizon_end = obs_dates + pd.DateOffset(months=horizon_months)
    active_at_observation = event.isna() | event.gt(obs_dates)
    event_in_horizon = event.gt(obs_dates) & event.le(horizon_end)
    observed_event = event_in_horizon & (followup.isna() | event.le(followup))
    complete_followup = followup.ge(horizon_end) & active_at_observation

    labels = pd.Series(pd.NA, index=observations.index, dtype="Int8")
    labels.loc[complete_followup] = 0
    labels.loc[observed_event] = 1
    result = observations.copy()
    result[f"default_flag_next_{horizon_months}m"] = labels
    return result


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
