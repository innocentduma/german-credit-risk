import os; os.makedirs("results", exist_ok=True); os.makedirs("figs", exist_ok=True)
import json, numpy as np, pandas as pd, arviz as az, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import pymc as pm
from bond_probabilistic.data.synthetic import make_synthetic_world, TruthParams
from bond_probabilistic.inference.bayesian_models import hierarchical_hazard, sample, diagnostics
from bond_probabilistic.validation.metrics import discrimination, spiegelhalter_z, hosmer_lemeshow, reliability_table
from bond_probabilistic.validation.backtests import out_of_time_split
from bond_probabilistic.inference.calibration import calibration_slope_intercept
w = make_synthetic_world(0, 1500, 16); P = w["issuer_panel"].copy(); T = TruthParams()
P["year"] = pd.to_datetime(P.obs_date).dt.year
tr, va, te = out_of_time_split(P, "obs_date", "2009-12-31", "2011-12-31")
print(len(P), P.default_flag_next_12m.sum(), len(tr), tr.default_flag_next_12m.sum(), len(te), te.default_flag_next_12m.sum())
feats = ["leverage", "roa", "size_log_ta", "credit_cycle_obs"]; mu, sd = tr[feats].mean(), tr[feats].std()
Z = lambda d: ((d[feats] - mu) / sd).to_numpy()
sec_map = {s: i for i, s in enumerate(sorted(P.sector.unique()))}
tmin = tr.year.min(); tix = lambda d: (d.year - tmin).to_numpy()
nt = int(P.year.max() - tmin + 1)
# train-only model; time effects for test years are unseen => extend RW forward via zero-mean innovations (documented limitation): use macro-free predictive with v_T = last train value
m = hierarchical_hazard(Z(tr), tr.default_flag_next_12m.to_numpy(), tr.sector.map(sec_map).to_numpy(), None, feats)
idata = sample(m, draws=500, tune=700, chains=2, seed=1, target_accept=0.95)
dg = diagnostics(idata, ["a", "b", "s_u"]); print(dg)
post = idata.posterior; a = post["a"].values.reshape(-1); b = post["b"].values.reshape(-1, 4); u = post["u"].values.reshape(-1, len(sec_map)); 
# slope recovery: standardised coefficients => truth * sd
truth_std = np.array([T.beta_lev * sd["leverage"], T.beta_roa * sd["roa"], T.beta_size * sd["size_log_ta"], T.beta_macro * sd["credit_cycle_obs"] * 0.8])  # last: attenuated by proxy noise (approx)
rec = pd.DataFrame({"truth_std": truth_std, "post_mean": b.mean(0), "q05": np.quantile(b, .05, 0), "q95": np.quantile(b, .95, 0)}, index=feats); print(rec)
# OOT prediction: carry forward last-train time effect
def pd_draws(d):
    X = Z(d); s = d.sector.map(sec_map).to_numpy()
    eta = a[:, None] + b @ X.T + u[:, s]; return 1 - np.exp(-np.exp(eta))
pdt = pd_draws(te); pm_ = pdt.mean(0); y = te.default_flag_next_12m.to_numpy()
res = {"diag": dg, "slopes": rec.round(3).to_dict(), "n_test": int(len(te)), "n_test_def": int(y.sum()), "disc": discrimination(y, pm_),
       "spieg": spiegelhalter_z(y, pm_), "hl": hosmer_lemeshow(y, pm_), "cal_slope_int": calibration_slope_intercept(pm_, y),
       "mean_pred": float(pm_.mean()), "obs_rate": float(y.mean()), "oracle_AUC": discrimination(y, te.pd_true.to_numpy())["AUC"]}
print(json.dumps(res, indent=1, default=float)); json.dump(res, open("results/exp1.json", "w"), default=float, indent=1)
az.plot_trace(idata, var_names=["a", "b", "s_u"]); plt.tight_layout(); plt.savefig("figs/trace_hazard.png", dpi=90); plt.close()
rt = reliability_table(y, pm_, 8); fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
ax[0].plot([0, rt.p_mean.max()], [0, rt.p_mean.max()], "k--"); ax[0].plot(rt.p_mean, rt.obs, "o-"); ax[0].set(xlabel="mean predicted PD", ylabel="observed default rate", title="Reliability (synthetic OOT)")
from sklearn.metrics import roc_curve; fpr, tpr, _ = roc_curve(y, pm_); ax[1].plot(fpr, tpr); ax[1].plot([0, 1], [0, 1], "k--"); ax[1].set(title=f"ROC AUC={res['disc']['AUC']:.3f} (synthetic)", xlabel="FPR", ylabel="TPR")
plt.tight_layout(); plt.savefig("figs/calibration_roc.png", dpi=90)
