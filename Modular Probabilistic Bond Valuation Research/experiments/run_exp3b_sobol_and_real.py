import os; os.makedirs("results", exist_ok=True); os.makedirs("figs", exist_ok=True)
import json, numpy as np, pandas as pd, arviz as az, time
from bond_probabilistic.valuation.bond_pricer import BondSpec, CreditRatesParams, price_bond
from bond_probabilistic.rates.affine import Vasicek
from bond_probabilistic.uncertainty.sensitivity import sobol_indices
from bond_probabilistic.validation.real_data_audit import audit, distress_profile, empirical_leverage_prior
from bond_probabilistic.inference.bayesian_models import fit_filing_pathway
from bond_probabilistic.data.adapters import LoPuckiPredictorAdapter
Q = Vasicek(0.35, 0.035, 0.011); spec = BondSpec(maturity=5, coupon=0.06, freq=2)
names = ["lam0", "rec_mean", "r0", "rho", "sigma_x"]; bnds = np.array([[0.01, 0.06], [0.2, 0.6], [0.01, 0.05], [-0.6, 0.6], [0.2, 0.6]])
f = lambda X: np.array([price_bond(spec, CreditRatesParams(rates=Q, r0=x[2], lam0=x[0], rec_mean=x[1], rho=x[3], sigma_x=x[4], rec_gamma=0.4), n_paths=1500, seed=21)["price"] for x in X])
S = sobol_indices(f, bnds, 1500, seed=2); res = {"sobol": {"names": names, "S1": S["S1"].tolist(), "ST": S["ST"].tolist()}}; print(res)
e = json.load(open("results/exp3.json")); e["sobol"] = res["sobol"]; json.dump(e, open("results/exp3.json", "w"), indent=1)
U = "/mnt/user-data/uploads/"; case = pd.read_csv(U + "predictors_case_level.csv", low_memory=False); panel = pd.read_csv(U + "predictors_panel_long.csv", low_memory=False)
a = audit(case, panel); prof = distress_profile(case); lev = empirical_leverage_prior(case); print(json.dumps(a, indent=1, default=str)); print(prof.round(3)); print(lev)
ad = LoPuckiPredictorAdapter(U + "predictors_panel_long.csv"); ip = ad.issuer_panel(); ipr = ad.issuer_panel(real_only=True)
adapter = {"duplicates_resolved": int(ip.attrs.get("duplicates_resolved", -1)), "rows_pit_ok": len(ip), "rows_real_only": len(ipr), "imputed_share": float(ip.is_imputed.mean()), "dropped_pit": int(len(panel) - len(ip))}; print(adapter)
idata, cols, n7, n = fit_filing_pathway(case, 500, 600, 2, 0); s = az.summary(idata, var_names=["a", "b"]).round(3)
path = {"features": cols, "n7": n7, "n": n, "summary": s.to_dict(), "max_rhat": float(s.r_hat.max()), "min_ess": float(s.ess_bulk.min()), "divergences": int(idata.sample_stats["diverging"].sum())}; print(s)
json.dump({"audit": a, "profile": prof.round(4).reset_index().to_dict("records"), "lev_prior": lev, "adapter": adapter, "pathway": path}, open("results/exp4_real.json", "w"), indent=1, default=str)
