"""Distress waterfall: absolute priority with secured collateral, deficiency claims, and APR leakage."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Tranche:
    name: str
    claim: float                 # face + accrued, USD m
    rank: int                    # 0 = most senior unsecured class; secured handled via collateral_share
    collateral_share: float = 0  # fraction of distributable value pledged to this tranche (0 if unsecured)


@dataclass(frozen=True)
class WaterfallParams:
    ev_going_concern: float      # median going-concern EV (post-distress), USD m
    ev_sigma: float              # lognormal sigma of EV
    liq_haircut_mean: float = 0.45   # fraction of going-concern value lost in liquidation (Beta mean)
    liq_haircut_conc: float = 8.0
    p_reorg: float = 0.7
    admin_cost_frac: float = 0.04    # fraction of distributable value (reorg); higher in liquidation
    admin_cost_frac_liq: float = 0.08
    apr_leakage: float = 0.05        # share of senior entitlement redirected to junior classes in reorganisations
    senior_dip: float = 0.0          # DIP financing super-priority, USD m


def simulate_waterfall(tranches: list[Tranche], wp: WaterfallParams, n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Returns {tranche_name: recovery fraction of claim, shape (n,)} plus 'equity' value and 'scenario' (1=reorg)."""
    ev = wp.ev_going_concern * np.exp(wp.ev_sigma * rng.standard_normal(n) - 0.5 * wp.ev_sigma**2)
    reorg = rng.random(n) < wp.p_reorg
    h = rng.beta(wp.liq_haircut_mean * wp.liq_haircut_conc, (1 - wp.liq_haircut_mean) * wp.liq_haircut_conc, n)
    value = np.where(reorg, ev, ev * (1 - h))
    value = value * (1 - np.where(reorg, wp.admin_cost_frac, wp.admin_cost_frac_liq))
    value = np.maximum(value - wp.senior_dip, 0.0)
    rec = {t.name: np.zeros(n) for t in tranches}
    remaining = value.copy()
    # 1) secured collateral
    deficiency = {}
    pool0 = value.copy()
    for t in tranches:
        if t.collateral_share > 0:
            got = np.minimum(t.claim, t.collateral_share * pool0)
            got = np.minimum(got, remaining); rec[t.name] += got / t.claim; remaining -= got
            deficiency[t.name] = t.claim - got
        else:
            deficiency[t.name] = np.full(n, t.claim)
    # 2) unsecured classes by rank, pari passu inside rank (deficiency claims rank with senior unsecured = min rank)
    ranks = sorted({t.rank for t in tranches})
    for k, rk in enumerate(ranks):
        grp = [t for t in tranches if t.rank == rk]
        tot = sum(deficiency[t.name] for t in grp)
        pay = np.minimum(remaining, tot)
        for t in grp:
            rec[t.name] += np.where(tot > 0, pay * deficiency[t.name] / np.maximum(tot, 1e-12), 0.0) / t.claim
        remaining = remaining - pay
        if k == 0 and wp.apr_leakage > 0 and len(ranks) > 1:   # APR deviation: redirect a share of senior payout down
            leak = np.where(reorg, wp.apr_leakage * pay, 0.0)
            for t in grp: rec[t.name] -= np.where(tot > 0, leak * deficiency[t.name] / np.maximum(tot, 1e-12), 0.0) / t.claim
            remaining = remaining + leak
    rec = {k: np.clip(v, 0, 1) for k, v in rec.items()}
    rec["equity_value"] = np.maximum(remaining, 0); rec["scenario_reorg"] = reorg.astype(float); rec["distributable"] = value
    return rec


def loss_metrics(loss: np.ndarray, alpha: float = 0.99) -> dict[str, float]:
    """Expected loss, unexpected loss (sd), VaR_alpha, ES_alpha, economic capital = VaR - EL."""
    el = float(loss.mean()); var = float(np.quantile(loss, alpha)); es = float(loss[loss >= var].mean())
    return {"EL": el, "UL_sd": float(loss.std(ddof=1)), "VaR": var, "ES": es, "EC": var - el}
