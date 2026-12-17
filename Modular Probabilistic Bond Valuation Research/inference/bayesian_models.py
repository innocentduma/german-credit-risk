"""PyMC models. Each constructor validates identification prerequisites before building the model."""
from __future__ import annotations
import numpy as np
import pandas as pd


def bayes_vasicek(r: np.ndarray, dt: float):
    """Exact-transition Bayesian Vasicek: r_{t+1} | r_t ~ N(theta + (r_t-theta)e^{-k dt}, s^2 (1-e^{-2k dt})/(2k)).
    Weakly informative priors on annualised parameters; kappa has a half-normal prior to regularise the well-known
    weak identification of mean reversion in short samples."""
    import pymc as pm, pytensor.tensor as pt
    r = np.asarray(r, float)
    with pm.Model() as m:
        kappa = pm.HalfNormal("kappa", 1.0); theta = pm.Normal("theta", float(r.mean()), 0.03)
        sigma = pm.HalfNormal("sigma", 0.03)
        e = pt.exp(-kappa * dt); mu = theta + (r[:-1] - theta) * e; sd = sigma * pt.sqrt((1 - e**2) / (2 * kappa))
        pm.Normal("r_next", mu, sd, observed=r[1:])
    return m


def hierarchical_hazard(X: np.ndarray, y: np.ndarray, sector_idx: np.ndarray, time_idx: np.ndarray | None, feature_names: list[str]):
    """Discrete-time hazard with cloglog link:  P(default in period) = 1-exp(-exp(eta)).
    eta = a + X b + u_sector + v_time ;  u ~ N(0, s_u) (non-centred), v_t = RW(1) with innovation sd s_v.
    Rejects single-class data: a PD model cannot be identified from defaults alone."""
    import pymc as pm, pytensor.tensor as pt
    y = np.asarray(y, int)
    if set(np.unique(y)) != {0, 1}: raise ValueError("Need both default and non-default person-periods to identify PD")
    if not np.isfinite(X).all(): raise ValueError("X has non-finite values; impute train-only")
    ns = int(sector_idx.max() + 1); nt = int(time_idx.max() + 1) if time_idx is not None else 1
    with pm.Model(coords={"feat": feature_names, "sector": np.arange(ns), "time": np.arange(nt)}) as m:
        a = pm.Normal("a", -4.0, 1.5); b = pm.Normal("b", 0, 0.7, dims="feat")
        s_u = pm.HalfNormal("s_u", 0.5); z_u = pm.Normal("z_u", 0, 1, dims="sector"); u = pm.Deterministic("u", z_u * s_u, dims="sector")
        eta = a + pt.dot(X, b) + u[sector_idx]
        if time_idx is not None:   # optional latent time effect (RW1); unusable out of time without a macro driver
            s_v = pm.HalfNormal("s_v", 0.3); v = pm.GaussianRandomWalk("v", sigma=s_v, init_dist=pm.Normal.dist(0, 0.5), dims="time")
            eta = eta + v[time_idx]
        p = pm.Deterministic("pd", 1 - pt.exp(-pt.exp(eta)))
        pm.Bernoulli("y", p=p, observed=y)
    return m


def beta_regression(X: np.ndarray, y: np.ndarray, group_idx: np.ndarray, n_groups: int):
    """Recovery ~ Beta(mu phi, (1-mu) phi), logit mu = X b + g[group] (partial pooling by seniority/industry)."""
    import pymc as pm, pytensor.tensor as pt
    y = np.clip(np.asarray(y, float), 1e-3, 1 - 1e-3)
    with pm.Model() as m:
        b = pm.Normal("b", 0, 1.0, shape=X.shape[1]); s_g = pm.HalfNormal("s_g", 1.0)
        z = pm.Normal("z", 0, 1, shape=n_groups); mu0 = pm.Normal("mu0", 0, 1.5)
        mu = pm.math.sigmoid(mu0 + pt.dot(X, b) + (z * s_g)[group_idx]); phi = pm.Gamma("phi", 2.0, 0.2)
        pm.Beta("rec", mu * phi, (1 - mu) * phi, observed=y)
    return m


def sample(model, draws=600, tune=600, chains=2, seed=0, target_accept=0.9):
    import pymc as pm, arviz as az
    with model:
        idata = pm.sample(draws=draws, tune=tune, chains=chains, cores=1, random_seed=seed, target_accept=target_accept, progressbar=False)
    return idata


def diagnostics(idata, var_names=None) -> dict:
    import arviz as az
    s = az.summary(idata, var_names=var_names)
    return {"max_rhat": float(s["r_hat"].max()), "min_ess_bulk": float(s["ess_bulk"].min()),
            "divergences": int(idata.sample_stats["diverging"].sum())}


def fit_filing_pathway(case_df: pd.DataFrame, draws=500, tune=500, chains=2, seed=0):
    """What the REAL (bankruptcy-only) data supports: association of fy1 features with Chapter 7 vs 11 *given* bankruptcy.
    NOT a default model: estimand is P(ch7 | bankrupt, ch in {7,11}, features)."""
    import pymc as pm
    d = case_df[case_df["chapter"].astype(str).isin(["7", "11"])]
    cols = ["altman_z_fy1", "leverage_fy1", "roa_fy1", "size_log_ta_fy1"]
    X = d[cols].apply(pd.to_numeric, errors="coerce"); keep = X.notna().all(1); X, d = X[keep], d[keep]
    Xs = ((X - X.mean()) / X.std(ddof=0)).to_numpy(); y = (d["chapter"].astype(str) == "7").astype(int).to_numpy()
    with pm.Model() as m:
        a = pm.Normal("a", -3.5, 1.5); b = pm.Normal("b", 0, 0.5, shape=len(cols))
        pm.Bernoulli("y", p=pm.math.sigmoid(a + pm.math.dot(Xs, b)), observed=y)
        idata = pm.sample(draws=draws, tune=tune, chains=chains, cores=1, random_seed=seed, progressbar=False, target_accept=0.95)
    return idata, cols, int(y.sum()), int(len(y))
