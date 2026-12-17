"""Monte-Carlo pricer for defaultable fixed/floating bonds with joint (rate, hazard, recovery) dynamics.

State under Q (pricing measure):
    r_t     : Vasicek short rate
    x_t     : OU log-hazard, lambda_t = exp(x_t); corr(dW_r, dW_x) = rho  (wrong-way risk when rho != 0)
    tau     : first time  int_0^t lambda ds >= E, E ~ Exp(1)           (Cox / doubly-stochastic construction)
    R       : Beta recovery of face, mean logit shifted by -gamma * standardised x at default (stress => lower R)
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from scipy.special import logit, expit
from ..rates.affine import Vasicek
from ..rates.simulation import mc_discount_factor


@dataclass(frozen=True)
class BondSpec:
    maturity: float = 5.0
    coupon: float = 0.06             # fixed coupon rate, or margin if floating
    freq: int = 2
    face: float = 100.0
    floating: bool = False
    floor: float = 0.0               # floor on floating index
    amort: tuple[float, ...] = ()    # fraction of original face repaid at each coupon date (cumulative <= 1), len = n_coupons or ()
    call_schedule: dict[float, float] = field(default_factory=dict)  # {time_years: call price as % of outstanding}


@dataclass(frozen=True)
class CreditRatesParams:
    rates: Vasicek                    # interpreted under Q
    r0: float
    lam0: float                       # initial hazard
    kappa_x: float = 0.5
    xbar: float | None = None         # long-run log hazard under Q; default = log(lam0)
    sigma_x: float = 0.35
    rho: float = 0.0                  # corr(dW_r, dW_x)
    rec_mean: float = 0.4
    rec_conc: float = 6.0
    rec_gamma: float = 0.0            # sensitivity of recovery logit to standardised hazard state
    rec_lag: float = 1.0              # years from default to recovery payment


def simulate_state(p: CreditRatesParams, horizon: float, spy: int, n: int, seed: int):
    rng = np.random.default_rng(seed); steps = int(round(horizon * spy)); dt = 1 / spy
    half = n // 2; z1 = rng.standard_normal((half, steps)); z2 = rng.standard_normal((half, steps))
    z1 = np.vstack([z1, -z1]); z2 = np.vstack([z2, -z2])   # antithetic
    zr = z1; zx = p.rho * z1 + np.sqrt(1 - p.rho**2) * z2
    r = np.empty((n, steps + 1)); x = np.empty((n, steps + 1)); r[:, 0] = p.r0
    xbar = np.log(p.lam0) if p.xbar is None else p.xbar; x[:, 0] = np.log(p.lam0)
    e = np.exp(-p.kappa_x * dt); sdx = p.sigma_x * np.sqrt((1 - e**2) / (2 * p.kappa_x))
    for t in range(steps):
        r[:, t + 1] = p.rates.exact_step(r[:, t], dt, zr[:, t]); x[:, t + 1] = xbar + (x[:, t] - xbar) * e + sdx * zx[:, t]
    lam = np.exp(x); H = np.hstack([np.zeros((n, 1)), np.cumsum(lam[:, :-1] * dt, axis=1)])
    E = rng.exponential(size=n)
    crossed = H >= E[:, None]
    tau_idx = np.where(crossed.any(1), crossed.argmax(1), steps + 1)   # step index at which default is recognised
    sx = sdx / np.sqrt(1 - e**2)
    return {"r": r, "x": x, "lam": lam, "tau_idx": tau_idx, "dt": dt, "steps": steps, "xbar": xbar, "sx": sx, "rng": rng}


def price_bond(spec: BondSpec, p: CreditRatesParams, n_paths: int = 20000, spy: int = 12, seed: int = 0,
               risk_free: bool = False) -> dict:
    """Price a bond. Returns mean price per 100 face, MC std.error, path PVs, survival-weighted diagnostics."""
    st = simulate_state(p, spec.maturity, spy, n_paths, seed); n, steps, dt = n_paths, st["steps"], st["dt"]
    r, x, tau = st["r"], st["x"], st["tau_idx"]
    if risk_free: tau = np.full(n, steps + 1)
    DF = mc_discount_factor(r, dt)
    step_per_cpn = spy // spec.freq; cpn_steps = np.arange(step_per_cpn, steps + 1, step_per_cpn)
    ncp = len(cpn_steps)
    amort = np.zeros(ncp); amort[:len(spec.amort)] = spec.amort[:ncp]
    amort[-1] = max(1 - amort[:-1].sum(), 0)                       # remaining principal at maturity
    outstanding_before = 1 - np.concatenate([[0], np.cumsum(amort)[:-1]])
    # recovery draws
    sxs = st["sx"]; std_x = (x[np.arange(n), np.minimum(tau, steps)] - st["xbar"]) / max(sxs, 1e-12)
    mlogit = logit(p.rec_mean) - p.rec_gamma * std_x; m = expit(mlogit)
    R = st["rng"].beta(m * p.rec_conc, (1 - m) * p.rec_conc)
    # flows (PV0), shape (n, ncp)
    idx = cpn_steps
    if spec.floating:
        index = np.maximum(r[:, idx - step_per_cpn], spec.floor)          # reset in advance on short rate (proxy for Libor/SOFR)
        cpn_rate = index + spec.coupon
    else:
        cpn_rate = np.full((n, ncp), spec.coupon)
    accr = cpn_rate / spec.freq * outstanding_before[None, :] * spec.face
    prin = amort[None, :] * spec.face
    alive_at = (tau[:, None] > idx[None, :])                               # no default up to and including coupon date
    pv_reg = (accr + prin) * alive_at * DF[:, idx]
    # default: recovery on outstanding face at default, paid after rec_lag
    d = tau <= steps
    d_idx = np.minimum(tau, steps)
    out_at_default = np.interp(d_idx / spy, np.concatenate([[0], idx / spy]), np.concatenate([[1], 1 - np.cumsum(amort)]))
    out_at_default = np.where(d_idx / spy <= 0, 1, out_at_default)
    pv_rec = np.where(d, R * out_at_default * spec.face * DF[np.arange(n), d_idx] * np.exp(-r[np.arange(n), d_idx] * p.rec_lag), 0.0)
    pv = pv_reg.sum(1) + pv_rec
    # callable: Longstaff-Schwartz on call dates (issuer minimises holder value)
    call_info = {}
    if spec.call_schedule:
        pv, call_info = _apply_calls(spec, pv_reg, pv_rec, DF, r, x, tau, idx, outstanding_before, amort, spy, n, steps)
    se = pv.std(ddof=1) / np.sqrt(n)
    return {"price": float(pv.mean()), "se": float(se), "pv_paths": pv, "default_prob": float(d.mean()),
            "mean_recovery": float(R[d].mean()) if d.any() else float("nan"), **call_info}


def _apply_calls(spec, pv_reg, pv_rec, DF, r, x, tau, idx, out_before, amort, spy, n, steps):
    """Longstaff-Schwartz for an issuer call. Holder value under a policy `called_at` (coupon index, ncp = never):
    flows up to the call date, with that date's principal replaced by the call price; recovery only if default
    precedes the call (paths that default never get called)."""
    ncp = len(idx); called_at = np.full(n, ncp)
    call_k = {int(round(t * spy)): v for t, v in spec.call_schedule.items() if int(round(t * spy)) in set(idx.tolist())}
    cum0 = np.hstack([np.zeros((n, 1)), np.cumsum(pv_reg, axis=1)])        # cum0[:, j] = sum of first j regular flows
    prin_pv = amort[None, :] * spec.face * DF[:, idx] * (tau[:, None] > idx[None, :])

    def policy_pv(ca):
        pv = np.where(ca == ncp, cum0[:, ncp] + pv_rec, 0.0)
        for step, price in call_k.items():
            c = int(np.where(idx == step)[0][0]); m = ca == c
            call_leg = price / 100 * out_before[c] * spec.face * DF[:, step] * (tau > step)
            pv = pv + np.where(m, cum0[:, c + 1] - prin_pv[:, c] + call_leg + pv_rec * (tau <= step), 0.0)
        return pv

    for step in sorted(call_k, reverse=True):
        j = int(np.where(idx == step)[0][0]); alive = (tau > step) & (called_at > j)
        if alive.sum() < 50: continue
        cont_k = (policy_pv(called_at) - cum0[:, j + 1]) / DF[:, step]       # PV at call date of what holder gets if not called now
        K = call_k[step] / 100 * out_before[j] * spec.face
        B = np.column_stack([np.ones(n), r[:, step], x[:, step], r[:, step] ** 2, x[:, step] ** 2, r[:, step] * x[:, step]])
        coef, *_ = np.linalg.lstsq(B[alive], cont_k[alive], rcond=None)
        called_at = np.where(alive & (B @ coef > K), j, called_at)
    pv = policy_pv(called_at)
    return pv, {"call_prob": float((called_at < ncp).mean())}


def yield_to_price(price: float, spec: BondSpec) -> float:
    """Flat-yield (semiannual-compounded) from a price for a plain bullet bond; for spread reporting."""
    from scipy.optimize import brentq
    n = int(spec.maturity * spec.freq); c = spec.coupon * spec.face / spec.freq
    f = lambda y: sum(c / (1 + y / spec.freq) ** k for k in range(1, n + 1)) + spec.face / (1 + y / spec.freq) ** n - price
    return brentq(f, -0.05, 2.0)
