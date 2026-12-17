"""End-to-end composed pricing graph with paired posterior draws and an audit trail.

scenario index m  ->  rates params theta_r^(m)  --\
                      PD^(m) (physical, 1y)  -> P->Q map pi^(m) -> lambda_Q^(m) --> price^(m)
                      recovery mean R^(m)  ----/ (shared macro stress s^(m) can drive all three)
"""
from __future__ import annotations
import json, hashlib, time
import numpy as np
from .interfaces import Port, StochasticMap, ModelGraph
from .consistency import pd_physical_to_risk_neutral
from ..rates.affine import Vasicek
from ..valuation.bond_pricer import BondSpec, CreditRatesParams, price_bond

P_PD = Port("pd_1y", "1", "P", 1.0); P_LAM = Port("lambda_q", "1/yr", "Q", None); P_R = Port("rec_mean"); P_PRICE = Port("price", "per100")
P_RATE = Port("rate_params", "mixed", "Q"); P_PI = Port("rp_ratio", "1", "n/a")


def build_pricing_graph(spec: BondSpec, r0: float, paths_per_draw: int = 4000, rec_conc: float = 6.0, rec_gamma: float = 0.0,
                        rho: float = 0.0, sigma_x: float = 0.35) -> ModelGraph:
    def pd_to_lam(x, rng): return {"lambda_q": pd_physical_to_risk_neutral(x["pd_1y"], 1.0, x["rp_ratio"])}
    def value(x, rng):
        n = len(x["lambda_q"]); out = np.empty(n)
        for m in range(n):   # paired: the m-th draw of EVERY input is used together
            rp = x["rate_params"][m]; q = Vasicek(rp[0], rp[1], rp[2])
            out[m] = price_bond(spec, CreditRatesParams(q, r0, float(x["lambda_q"][m]), sigma_x=sigma_x, rho=rho, rec_mean=float(x["rec_mean"][m]),
                                                        rec_conc=rec_conc, rec_gamma=rec_gamma), n_paths=paths_per_draw, seed=int(rng.integers(1 << 30)))["price"]
        return {"price": out}
    g = ModelGraph()
    g.add(StochasticMap("pd_to_lambdaQ", (P_PD, P_PI), (P_LAM,), pd_to_lam, ("lambda_Q = -ln(1-PD_P) * pi (risk-premium ratio); pi from market, not default data",)))
    g.add(StochasticMap("bond_value", (P_LAM, P_R, P_RATE), (P_PRICE,), value, ("Q-measure Vasicek rates; Cox default; Beta recovery of face; RFV with lag",)))
    return g


def audit_record(log: list[dict], inputs: dict, outputs: dict, config: dict) -> dict:
    """Machine-readable audit trail: module versions, assumptions, input hashes, summary stats of outputs."""
    h = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]
    return {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "config": config, "modules": log,
            "input_hashes": {k: h(v) for k, v in inputs.items()},
            "price_summary": {q: float(np.quantile(outputs["price"], p)) for q, p in (("q05", .05), ("q50", .5), ("q95", .95))} | {"mean": float(outputs["price"].mean())}}
