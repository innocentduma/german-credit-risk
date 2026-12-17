"""One-factor affine short-rate models with closed-form zero-coupon bonds.

Under the risk-neutral measure Q:  dr = k(theta_Q - r)dt + sigma r^gamma dW,  gamma in {0 (Vasicek), 1/2 (CIR)}.
P(t,T) = A(tau) exp(-B(tau) r),   tau = T - t.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class Vasicek:
    """Vasicek: P-measure dr = kappa(theta - r)dt + sigma dW; market price of risk lam (constant) so that
    theta_Q = theta - lam*sigma/kappa. Sign convention: dW^Q = dW + lam dt."""
    kappa: float; theta: float; sigma: float; lam: float = 0.0

    @property
    def theta_q(self) -> float:
        return self.theta - self.lam * self.sigma / self.kappa

    def B(self, tau: ArrayLike) -> np.ndarray:
        tau = np.asarray(tau, float)
        return (1 - np.exp(-self.kappa * tau)) / self.kappa

    def lnA(self, tau: ArrayLike) -> np.ndarray:
        k, s, tq = self.kappa, self.sigma, self.theta_q
        tau = np.asarray(tau, float); B = self.B(tau)
        return (tq - s**2 / (2 * k**2)) * (B - tau) - s**2 * B**2 / (4 * k)

    def zcb(self, r: ArrayLike, tau: ArrayLike) -> np.ndarray:
        return np.exp(self.lnA(tau) - self.B(tau) * np.asarray(r, float))

    def yield_(self, r: ArrayLike, tau: float) -> np.ndarray:
        return -(self.lnA(tau) - self.B(tau) * np.asarray(r, float)) / tau

    def exact_step(self, r: np.ndarray, dt: float, z: np.ndarray) -> np.ndarray:
        e = np.exp(-self.kappa * dt); sd = self.sigma * np.sqrt((1 - e**2) / (2 * self.kappa))
        return self.theta + (r - self.theta) * e + sd * z

    def forward_rate(self, r: float, tau: float, h: float = 1e-5) -> float:
        return float(-(np.log(self.zcb(r, tau + h)) - np.log(self.zcb(r, tau - h))) / (2 * h))

    def decompose_yield(self, r0: float, tau: float) -> dict[str, float]:
        """Yield = expectations (P-measure average short rate) + convexity(Jensen) + risk premium."""
        k, s = self.kappa, self.sigma
        grid = np.linspace(0, tau, 2001)
        exp_short = self.theta + (r0 - self.theta) * np.exp(-k * grid)
        expectations = float(np.trapezoid(exp_short, grid) / tau)
        y = float(self.yield_(r0, tau))
        B = self.B(tau); conv = -(s**2 / (2 * k**2)) * (1 - B / tau) + s**2 * B**2 / (4 * k * tau)  # Jensen/convexity part of the yield
        convexity = float(conv)
        term_premium = y - expectations - convexity
        return {"yield": y, "expectations": expectations, "convexity": convexity, "risk_premium": term_premium}


@dataclass(frozen=True)
class CIR:
    """CIR under Q: dr = kappa(theta - r)dt + sigma sqrt(r) dW. Feller: 2*kappa*theta >= sigma^2."""
    kappa: float; theta: float; sigma: float

    @property
    def feller_ok(self) -> bool:
        return 2 * self.kappa * self.theta >= self.sigma**2

    def _gamma(self): return np.sqrt(self.kappa**2 + 2 * self.sigma**2)

    def B(self, tau):
        tau = np.asarray(tau, float); g = self._gamma(); e = np.exp(g * tau) - 1
        return 2 * e / ((g + self.kappa) * e + 2 * g)

    def lnA(self, tau):
        tau = np.asarray(tau, float); g = self._gamma(); k = self.kappa
        num = 2 * g * np.exp((k + g) * tau / 2)
        den = (g + k) * (np.exp(g * tau) - 1) + 2 * g
        return (2 * k * self.theta / self.sigma**2) * np.log(num / den)

    def zcb(self, r, tau): return np.exp(self.lnA(tau) - self.B(tau) * np.asarray(r, float))

    def exact_step(self, r: np.ndarray, dt: float, rng: np.random.Generator) -> np.ndarray:
        """Exact transition: r_{t+dt} = c * noncentral_chi2(df, nc)."""
        k, th, s = self.kappa, self.theta, self.sigma
        c = s**2 * (1 - np.exp(-k * dt)) / (4 * k); df = 4 * k * th / s**2
        nc = r * np.exp(-k * dt) / c
        return c * rng.noncentral_chisquare(df, nc)
