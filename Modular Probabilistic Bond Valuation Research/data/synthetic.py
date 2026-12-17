"""Synthetic generator with KNOWN ground truth, emitting canonical tables.

Everything produced here is SYNTHETIC. Results from it demonstrate code correctness and parameter
recovery, never empirical performance.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd

SECTORS = ["D", "E", "G", "H", "I"]
SENIOR = ["senior_secured", "senior_unsecured", "subordinated"]
REC_MEAN = {"senior_secured": 0.65, "senior_unsecured": 0.40, "subordinated": 0.22}


@dataclass(frozen=True)
class TruthParams:
    beta0: float = -5.2          # baseline log-hazard (annual, cloglog link)
    beta_lev: float = 2.2        # leverage effect
    beta_roa: float = -7.0       # profitability effect
    beta_size: float = -0.3     # log-size effect
    beta_macro: float = 0.9      # loading on credit-cycle factor
    sector_sd: float = 0.35      # random-effect sd
    kappa_r: float = 0.35; theta_r: float = 0.035; sigma_r: float = 0.011  # Vasicek short rate
    rec_conc: float = 6.0        # Beta concentration for recoveries
    rec_macro: float = -0.35     # recovery shift (logit) per unit macro stress


def simulate_macro(T: int, rng: np.random.Generator, p: TruthParams = TruthParams()) -> pd.DataFrame:
    """Annual credit-cycle factor z_t (AR(1)) and short rate r_t (exact Vasicek discretisation)."""
    z = np.zeros(T); r = np.zeros(T); r[0] = p.theta_r
    for t in range(1, T):
        z[t] = 0.55 * z[t - 1] + 0.83 * rng.standard_normal()
        e = np.exp(-p.kappa_r)
        sd = p.sigma_r * np.sqrt((1 - e**2) / (2 * p.kappa_r))
        r[t] = p.theta_r + (r[t - 1] - p.theta_r) * e + sd * rng.standard_normal() + 0.004 * z[t] * 0.0
    dates = pd.date_range("2000-12-31", periods=T, freq="YE")
    return pd.DataFrame({"obs_date": dates, "credit_cycle": z, "short_rate": r})


def simulate_issuer_panel(n_issuers: int = 1500, T: int = 20, seed: int = 0, p: TruthParams = TruthParams()):
    """Discrete-time hazard DGP: P(default in year t+1 | x_t) = 1 - exp(-exp(eta_t)) (cloglog)."""
    rng = np.random.default_rng(seed)
    macro = simulate_macro(T + 1, rng, p)
    sec = rng.choice(SECTORS, n_issuers); u_sec = dict(zip(SECTORS, rng.normal(0, p.sector_sd, len(SECTORS))))
    size0 = rng.normal(6.0, 1.2, n_issuers); lev = np.clip(rng.beta(4, 5, n_issuers), 0.05, 1.3)
    roa = rng.normal(0.04, 0.05, n_issuers)
    rows = []
    for i in range(n_issuers):
        alive = True; l, ro = lev[i], roa[i]; start = int(rng.integers(0, 6))
        for t in range(start, T):
            z = macro.loc[t, "credit_cycle"]
            eta = (p.beta0 + p.beta_lev * l + p.beta_roa * ro + p.beta_size * (size0[i] - 6) + p.beta_macro * z + u_sec[sec[i]])
            pd_true = 1 - np.exp(-np.exp(eta))
            d = rng.random() < pd_true
            obs = macro.loc[t, "obs_date"]
            rows.append((f"I{i:05d}", obs, obs + pd.Timedelta(days=90), sec[i], "US", l, ro, size0[i], z, pd_true, int(d)))
            if d: break
            l = float(np.clip(l + 0.15 * (0.55 - l) + 0.35 * -ro * 0.2 + rng.normal(0, 0.04), 0.02, 1.6))
            ro = float(0.6 * ro + 0.4 * 0.04 + rng.normal(0, 0.025) - 0.01 * max(z, 0))
    df = pd.DataFrame(rows, columns=["issuer_id", "obs_date", "available_date", "sector", "country", "leverage",
                                     "roa", "size_log_ta", "credit_cycle_true", "pd_true", "default_flag_next_12m"])
    rng2 = np.random.default_rng(seed + 777)
    df["credit_cycle_obs"] = df["credit_cycle_true"] + rng2.normal(0, 0.25, len(df))  # observable point-in-time spread proxy (noisy)
    df["total_assets"] = np.exp(df["size_log_ta"]); df["total_liabilities"] = df["leverage"] * df["total_assets"]
    df["rating_pit"] = pd.cut(df["pd_true"], [0, 0.002, 0.005, 0.012, 0.03, 0.08, 1.0],
                              labels=["A", "BBB", "BB", "B", "CCC", "CC_C"], include_lowest=True).astype(str)
    return df, macro, p


def simulate_recoveries(defaults: pd.DataFrame, macro: pd.DataFrame, seed: int = 1, p: TruthParams = TruthParams()) -> pd.DataFrame:
    """Beta recoveries: mean = logistic(logit(m_seniority) + rec_macro * z_t); known timing for 80%."""
    rng = np.random.default_rng(seed)
    rows = []
    zmap = dict(zip(macro["obs_date"], macro["credit_cycle"]))
    for _, d in defaults.iterrows():
        for k, sen in enumerate(rng.choice(SENIOR, size=int(rng.integers(1, 4)), replace=False)):
            m0 = REC_MEAN[sen]; z = zmap.get(d["obs_date"], 0.0)
            m = 1 / (1 + np.exp(-(np.log(m0 / (1 - m0)) + p.rec_macro * z)))
            rec = rng.beta(m * p.rec_conc, (1 - m) * p.rec_conc)
            lag = rng.gamma(4.0, 0.45)  # years to resolution
            known = rng.random() < 0.8
            rows.append((f"{d['issuer_id']}-B{k}", d["issuer_id"], sen, d["obs_date"] + pd.Timedelta(days=365),
                         rec, "ultimate_nominal", (d["obs_date"] + pd.Timedelta(days=int(365 + 365 * lag))) if known else pd.NaT,
                         "observed" if known else "unknown", z))
    return pd.DataFrame(rows, columns=["instrument_id", "issuer_id", "seniority", "default_date", "recovery_pct_face",
                                       "recovery_basis", "recovery_date", "recovery_timing_flag", "credit_cycle_true"])


def simulate_yield_curve_panel(T: int = 240, seed: int = 2, p: TruthParams = TruthParams(),
                               maturities=(0.5, 1, 2, 3, 5, 7, 10), meas_sd: float = 0.0006) -> pd.DataFrame:
    """Monthly Vasicek (P-measure) short rate; yields from risk-neutral Vasicek with constant market price of risk."""
    from ..rates.affine import Vasicek
    rng = np.random.default_rng(seed)
    dt = 1 / 12; model = Vasicek(p.kappa_r, p.theta_r, p.sigma_r, lam=-0.15)
    e = np.exp(-p.kappa_r * dt); sd = p.sigma_r * np.sqrt((1 - e**2) / (2 * p.kappa_r))
    r = np.empty(T); r[0] = p.theta_r
    for t in range(1, T): r[t] = p.theta_r + (r[t - 1] - p.theta_r) * e + sd * rng.standard_normal()
    Y = np.column_stack([model.yield_(r, m) for m in maturities]) + rng.normal(0, meas_sd, (T, len(maturities)))
    out = pd.DataFrame(Y, columns=[f"y{m}" for m in maturities]); out.insert(0, "obs_date", pd.date_range("2000-01-31", periods=T, freq="ME"))
    out["short_rate_true"] = r
    return out


def make_synthetic_world(seed: int = 0, n_issuers: int = 1200, T: int = 20) -> dict[str, pd.DataFrame]:
    panel, macro, p = simulate_issuer_panel(n_issuers, T, seed)
    d = panel[panel["default_flag_next_12m"] == 1]
    rec = simulate_recoveries(d, macro, seed + 1, p)
    yc = simulate_yield_curve_panel(seed=seed + 2, p=p)
    return {"issuer_panel": panel, "macro": macro, "recoveries": rec, "yield_curve": yc, "truth": pd.DataFrame([asdict(p)])}
