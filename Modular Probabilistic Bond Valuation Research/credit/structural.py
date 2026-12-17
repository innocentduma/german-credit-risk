"""Merton-type structural credit: pricing, implied asset value/vol, PD, and mapping to hazard rates."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.stats import norm
from scipy.optimize import fsolve, brentq


@dataclass(frozen=True)
class Merton:
    """Assets dV = mu V dt + sigma V dW; zero-coupon debt of face D due at T; risk-free rate r."""
    V: float; D: float; T: float; r: float; sigma: float; mu: float | None = None

    @property
    def d1(self): return (np.log(self.V / self.D) + (self.r + 0.5 * self.sigma**2) * self.T) / (self.sigma * np.sqrt(self.T))
    @property
    def d2(self): return self.d1 - self.sigma * np.sqrt(self.T)

    def equity(self) -> float:
        return float(self.V * norm.cdf(self.d1) - self.D * np.exp(-self.r * self.T) * norm.cdf(self.d2))

    def debt(self) -> float:
        return float(self.V - self.equity())

    def put(self) -> float:
        return float(self.D * np.exp(-self.r * self.T) * norm.cdf(-self.d2) - self.V * norm.cdf(-self.d1))

    def pd_q(self) -> float:
        return float(norm.cdf(-self.d2))

    def distance_to_default(self) -> float:
        mu = self.r if self.mu is None else self.mu
        return float((np.log(self.V / self.D) + (mu - 0.5 * self.sigma**2) * self.T) / (self.sigma * np.sqrt(self.T)))

    def pd_p(self) -> float:
        return float(norm.cdf(-self.distance_to_default()))

    def credit_spread(self) -> float:
        y = -np.log(self.debt() / self.D) / self.T
        return float(y - self.r)

    def expected_recovery_ratio_q(self) -> float:
        """E^Q[V_T | V_T<D] / D."""
        pdq = self.pd_q()
        return float(np.exp(self.r * self.T) * self.V * norm.cdf(-self.d1) / (self.D * pdq)) if pdq > 1e-14 else 1.0


def implied_asset_value_vol(E: float, sigma_E: float, D: float, T: float, r: float) -> tuple[float, float]:
    """Solve E = BS call(V), sigma_E E = N(d1) sigma V (Ito link). Returns (V, sigma_V)."""
    def f(x):
        V, s = np.exp(x[0]), np.exp(x[1]); m = Merton(V, D, T, r, s)
        return [m.equity() - E, norm.cdf(m.d1) * s * V - sigma_E * E]
    x0 = [np.log(E + D), np.log(sigma_E * E / (E + D))]
    sol, info, ier, msg = fsolve(f, x0, full_output=True)
    if ier != 1: raise RuntimeError(f"implied asset solve failed: {msg}")
    return float(np.exp(sol[0])), float(np.exp(sol[1]))


def black_cox_default_prob(V: float, B: float, T: float, mu: float, sigma: float) -> float:
    """First-passage PD of GBM through constant barrier B<V (P-measure, reflection principle)."""
    nu = mu - 0.5 * sigma**2; b = np.log(B / V); s = sigma * np.sqrt(T)
    return float(norm.cdf((b - nu * T) / s) + np.exp(2 * nu * b / sigma**2) * norm.cdf((b + nu * T) / s))


def merton_jump_pd_mc(V, D, T, mu, sigma, lam_j, mu_j, sig_j, n, rng) -> float:
    """Merton-jump-diffusion terminal PD by Monte Carlo (compensated jumps)."""
    k = np.exp(mu_j + 0.5 * sig_j**2) - 1; N = rng.poisson(lam_j * T, n)
    J = rng.normal(mu_j * N, sig_j * np.sqrt(np.maximum(N, 0)))
    logV = np.log(V) + (mu - 0.5 * sigma**2 - lam_j * k) * T + sigma * np.sqrt(T) * rng.standard_normal(n) + J
    return float(np.mean(logV < np.log(D)))


def term_structure_of_pd(m: Merton, horizons: np.ndarray) -> np.ndarray:
    """Q- or P-PD curve using the same asset process at several horizons (debt face fixed)."""
    return np.array([Merton(m.V, m.D, h, m.r, m.sigma, m.mu).pd_p() for h in horizons])


def structural_to_hazard(pd_cum: np.ndarray, horizons: np.ndarray) -> np.ndarray:
    """Piecewise-constant forward hazards implied by a cumulative PD curve (monotone-enforced)."""
    H = -np.log1p(-np.maximum.accumulate(np.clip(pd_cum, 0, 1 - 1e-12)))
    return np.diff(np.concatenate([[0], H])) / np.diff(np.concatenate([[0], horizons]))
