import os; os.makedirs("results", exist_ok=True); os.makedirs("figs", exist_ok=True)
import json, time, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from bond_probabilistic.valuation.bond_pricer import BondSpec, CreditRatesParams, price_bond, yield_to_price
from bond_probabilistic.rates.affine import Vasicek
from bond_probabilistic.uncertainty.sensitivity import sobol_indices, variance_decomposition_nested
from bond_probabilistic.credit.structural import Merton, black_cox_default_prob, merton_jump_pd_mc, term_structure_of_pd, structural_to_hazard
from bond_probabilistic.credit.hazard import hazard_to_annual_pd
from bond_probabilistic.valuation.waterfall import Tranche, WaterfallParams, simulate_waterfall, loss_metrics
Q = Vasicek(0.35, 0.035, 0.011); out = {}
spec = BondSpec(maturity=5, coupon=0.06, freq=2)
base = dict(rates=Q, r0=0.035)
# 1) price vs hazard & recovery (RFV, independent) -- same grid as external reference table
rows = []
for pd5 in (.02, .05, .10, .20):
    lam = -np.log1p(-pd5) / 5
    for R in (.2, .4, .6):
        pr = price_bond(spec, CreditRatesParams(lam0=lam, rec_mean=R, rec_conc=1e5, sigma_x=1e-4, **base), n_paths=20000, seed=11)
        rows.append({"PD5": pd5, "R": R, "price": pr["price"], "se": pr["se"], "ytm": yield_to_price(pr["price"], spec)})
out["grid"] = rows; rf = price_bond(spec, CreditRatesParams(lam0=1e-9, **base), n_paths=20000, seed=11, risk_free=True); out["riskfree_price"] = rf["price"]
# 2) wrong-way risk: corr(rate shock, hazard shock) and recovery-hazard link
ww = []
for rho in (-0.6, 0.0, 0.6):
    for g in (0.0, 0.6):
        c = CreditRatesParams(lam0=0.03, rec_mean=0.4, rho=rho, rec_gamma=g, sigma_x=0.5, **base); p = price_bond(spec, c, n_paths=40000, seed=5)
        ww.append({"rho": rho, "rec_gamma": g, "price": p["price"], "se": p["se"], "mean_rec_at_default": p["mean_recovery"], "default_prob": p["default_prob"]})
out["wrong_way"] = ww
# 3) callable
cs = BondSpec(maturity=5, coupon=0.06, freq=2, call_schedule={2.0: 102.0, 3.0: 101.0, 4.0: 100.0})
cb = []
for lam in (0.01, 0.03, 0.08):
    c = CreditRatesParams(lam0=lam, rec_mean=0.4, sigma_x=0.4, **base); a = price_bond(spec, c, n_paths=30000, seed=7); b = price_bond(cs, c, n_paths=30000, seed=7)
    cb.append({"lam0": lam, "straight": a["price"], "callable": b["price"], "option_value": a["price"] - b["price"], "call_prob": b["call_prob"]})
out["callable"] = cb
# 4) Sobol global sensitivity of price (common random numbers => smooth surface)
names = ["lam0", "rec_mean", "r0", "rho", "sigma_x"]; bnds = np.array([[0.01, 0.06], [0.2, 0.6], [0.01, 0.05], [-0.6, 0.6], [0.2, 0.6]])
def f(X):
    return np.array([price_bond(spec, CreditRatesParams(rates=Q, r0=x[2], lam0=x[0], rec_mean=x[1], rho=x[3], sigma_x=x[4], rec_gamma=0.4), n_paths=1500, seed=21)["price"] for x in X])
t0 = time.time(); S = sobol_indices(f, bnds, 120, seed=1); out["sobol"] = {"names": names, "S1": S["S1"].tolist(), "ST": S["ST"].tolist(), "var": float(S["var"]), "secs": time.time() - t0}
# 5) nested epistemic vs aleatoric
rng = np.random.default_rng(3); lam_d = np.exp(rng.normal(np.log(0.03), 0.35, 30)); R_d = rng.beta(8, 12, 30)
def inner(i, n): return price_bond(spec, CreditRatesParams(lam0=lam_d[i], rec_mean=R_d[i], sigma_x=0.4, **base), n_paths=n, seed=100 + i)["pv_paths"]
out["nested"] = variance_decomposition_nested(None, inner, 30, 3000)
means = np.array([inner(i, 3000).mean() for i in range(30)]); out["price_param_dist"] = {"q05": float(np.quantile(means, .05)), "median": float(np.median(means)), "q95": float(np.quantile(means, .95))}
# 6) structural
m = Merton(V=160, D=100, T=5, r=0.035, sigma=0.25, mu=0.08); out["merton"] = {"pd_P_5y": m.pd_p(), "pd_Q_5y": m.pd_q(), "DD": m.distance_to_default(), "spread_bp": 1e4 * m.credit_spread(),
    "black_cox_pd5": black_cox_default_prob(160, 100, 5, 0.08, 0.25), "jump_pd5": merton_jump_pd_mc(160, 100, 5, 0.08, 0.2, 0.3, -0.15, 0.2, 400000, np.random.default_rng(0)),
    "recovery_ratio_Q": m.expected_recovery_ratio_q()}
h = np.array([1, 2, 3, 5.]); pdc = term_structure_of_pd(m, h); out["merton_term"] = {"pd_cum": pdc.tolist(), "fwd_hazard": structural_to_hazard(pdc, h).tolist()}
# 7) waterfall with distressed leverage prior (liabilities/assets one year before filing among bankrupt firms: q10/median/q90)
lev_prior = {k: v for k, v in json.load(open("results/exp4_real.json"))["lev_prior"].items() if k in ("q10", "median", "q90")}  # empirical bankrupt-firm L/A, fy1
wf = {}
for tag, lev in lev_prior.items():
    A = 1000.0; L = lev * A; tr = [Tranche("secured", 0.30 * L, 0, 0.6), Tranche("senior_unsec", 0.45 * L, 0), Tranche("sub", 0.25 * L, 1)]
    r = simulate_waterfall(tr, WaterfallParams(ev_going_concern=0.65 * A, ev_sigma=0.35), 40000, np.random.default_rng(1))
    wf[tag] = {t.name: {"mean": float(r[t.name].mean()), "q10": float(np.quantile(r[t.name], .1)), "q90": float(np.quantile(r[t.name], .9)), "P(full)": float((r[t.name] > 0.999).mean())} for t in tr}
    wf[tag]["EL_senior_unsec_loss"] = loss_metrics(1 - r["senior_unsec"])
out["waterfall"] = wf
json.dump(out, open("results/exp3.json", "w"), indent=1, default=float); print(json.dumps({k: out[k] for k in ("wrong_way", "callable", "sobol", "nested", "price_param_dist", "merton")}, indent=1, default=float))
print(pd.DataFrame(out["grid"]).round(3).to_string())
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6)); g = pd.DataFrame(out["grid"])
for R, d in g.groupby("R"): ax[0].plot(d.PD5, d.price, "o-", label=f"R={R}")
ax[0].axhline(out["riskfree_price"], color="k", ls="--"); ax[0].set(xlabel="5y scenario PD", ylabel="price", title="Price vs hazard/recovery"); ax[0].legend()
x = np.arange(5); ax[1].bar(x - .2, out["sobol"]["S1"], .4, label="S1"); ax[1].bar(x + .2, out["sobol"]["ST"], .4, label="ST"); ax[1].set_xticks(x, names, rotation=30); ax[1].legend(); ax[1].set_title("Sobol indices of price")
ax[2].hist(means, 12); ax[2].set(title="Price | parameter draws (epistemic)", xlabel="price"); plt.tight_layout(); plt.savefig("figs/pricing.png", dpi=90)
