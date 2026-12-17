"""Recovery rates as bounded random variables: Beta regression, mixture handling of 0/1 point masses, timing."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from scipy.optimize import minimize
from scipy.special import expit, logit, gammaln


def beta_params_from_mean_conc(m, phi): return m * phi, (1 - m) * phi


def squeeze01(y: np.ndarray, eps_n: float | None = None) -> np.ndarray:
    """Smithson-Verkuilen transform to the open interval (0,1): (y(n-1)+0.5)/n."""
    n = len(y); return (y * (n - 1) + 0.5) / n


def fit_beta_regression(X: np.ndarray, y: np.ndarray) -> dict:
    """MLE for mean link logit(m)=X b, constant concentration phi=exp(g). y must be in (0,1)."""
    y = np.clip(y, 1e-4, 1 - 1e-4); k = X.shape[1]
    def nll(th):
        b, g = th[:k], th[k]; m = expit(X @ b); phi = np.exp(g)
        a, c = m * phi, (1 - m) * phi
        return -np.sum(gammaln(phi) - gammaln(a) - gammaln(c) + (a - 1) * np.log(y) + (c - 1) * np.log1p(-y))
    res = minimize(nll, np.zeros(k + 1), method="BFGS")
    return {"beta": res.x[:k], "phi": float(np.exp(res.x[k])), "nll": float(res.fun), "cov": res.hess_inv[:k, :k], "success": bool(res.success)}


def predict_recovery_samples(fit: dict, X_new: np.ndarray, n: int, rng: np.random.Generator, param_draws: bool = True) -> np.ndarray:
    """Posterior-style predictive: draw beta ~ N(beta_hat, cov) (Laplace) then y ~ Beta. Shape (n, len(X_new))."""
    b = fit["beta"]
    B = rng.multivariate_normal(b, fit["cov"], n) if param_draws else np.tile(b, (n, 1))
    m = expit(B @ X_new.T); phi = fit["phi"]
    return rng.beta(m * phi, (1 - m) * phi)


def discount_recovery(rec_face: np.ndarray, years_to_resolution: np.ndarray, r: float, spread_discount: float = 0.0) -> np.ndarray:
    """PV at default of an ultimate nominal recovery paid after `years_to_resolution`."""
    return rec_face * np.exp(-(r + spread_discount) * years_to_resolution)


def impute_timing(observed_years: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Impute missing resolution times from the empirical (observed) distribution with Gamma smoothing.
    Imputation uncertainty is *kept* by drawing, never filled with a mean."""
    m, v = np.nanmean(observed_years), np.nanvar(observed_years)
    return rng.gamma(m**2 / v, v / m, n)
