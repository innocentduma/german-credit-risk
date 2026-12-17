import os; os.makedirs("results", exist_ok=True); os.makedirs("figs", exist_ok=True)
import json, numpy as np, pandas as pd, arviz as az, pymc as pm, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from bond_probabilistic.data.synthetic import make_synthetic_world, TruthParams, SENIOR
from bond_probabilistic.inference.bayesian_models import bayes_vasicek, beta_regression, sample, diagnostics
from bond_probabilistic.rates.affine import Vasicek
from bond_probabilistic.rates.simulation import ols_vasicek_ar1
from bond_probabilistic.validation.metrics import crps_samples, interval_coverage, mae
T = TruthParams(); w = make_synthetic_world(0, 1500, 16); out = {}
# ---- rates: Bayesian Vasicek on the (observed) short rate proxy y0.5 is biased; use true short rate as 'observed OIS' (documented)
yc = w["yield_curve"]; r = yc.short_rate_true.to_numpy()
m = bayes_vasicek(r, 1 / 12); idata = sample(m, 600, 600, 2, seed=2, target_accept=0.9); out["vasicek_diag"] = diagnostics(idata)
po = idata.posterior; k, th, sg = [po[x].values.reshape(-1) for x in ("kappa", "theta", "sigma")]
out["vasicek_post"] = {n: {"truth": t, "mean": float(v.mean()), "q05": float(np.quantile(v, .05)), "q95": float(np.quantile(v, .95))} for n, t, v in (("kappa", T.kappa_r, k), ("theta", T.theta_r, th), ("sigma", T.sigma_r, sg))}
out["vasicek_ols"] = ols_vasicek_ar1(r, 1 / 12)
# posterior over 5y discount factor and 10y yield (P-measure params; risk premium lam fixed at 0 here)
taus = np.array([1, 2, 5, 10]); idx = np.random.default_rng(0).choice(len(k), 400, replace=False)
DF = np.array([[Vasicek(k[i], th[i], sg[i]).zcb(r[-1], t) for t in taus] for i in idx]); out["DF_post_q05_q50_q95"] = np.quantile(DF, [.05, .5, .95], axis=0).tolist()
out["DF_truth_riskneutral_lam0"] = [float(Vasicek(T.kappa_r, T.theta_r, T.sigma_r).zcb(r[-1], t)) for t in taus]
# ---- recovery
rec = w["recoveries"].copy(); rec = rec[rec.recovery_pct_face.between(0, 1)]
sen = rec.seniority.map({s: i for i, s in enumerate(SENIOR)}).to_numpy(); X = rec[["credit_cycle_true"]].to_numpy()
cut = int(len(rec) * 0.7); order = np.argsort(pd.to_datetime(rec.default_date).to_numpy()); trn, tst = order[:cut], order[cut:]   # time-ordered split
mdl = beta_regression(X[trn], rec.recovery_pct_face.to_numpy()[trn], sen[trn], 3); id2 = sample(mdl, 500, 500, 2, seed=3); out["rec_diag"] = diagnostics(id2)
po = id2.posterior; B = po["b"].values.reshape(-1, 1); mu0 = po["mu0"].values.reshape(-1); z = po["z"].values.reshape(-1, 3); sgm = po["s_g"].values.reshape(-1); phi = po["phi"].values.reshape(-1)
eta = mu0[:, None] + (B @ X[tst].T) + (z * sgm[:, None])[:, sen[tst]]; mu = 1 / (1 + np.exp(-eta))
rng = np.random.default_rng(0); samp = rng.beta(mu * phi[:, None], (1 - mu) * phi[:, None]); y = rec.recovery_pct_face.to_numpy()[tst]
out["rec_eval"] = {"n_train": int(len(trn)), "n_test": int(len(tst)), "MAE_post_mean": mae(mu.mean(0), y), "MAE_global_mean_baseline": mae(np.full_like(y, rec.recovery_pct_face.to_numpy()[trn].mean()), y),
                   "CRPS_model": float(crps_samples(samp, y).mean()), "CRPS_baseline": float(crps_samples(rng.permutation(rec.recovery_pct_face.to_numpy()[trn])[:2000, None] * np.ones((1, len(y))), y).mean()),
                   "cover80": interval_coverage(samp, y, .8), "cover90": interval_coverage(samp, y, .9), "phi_post_mean": float(phi.mean()), "phi_truth": T.rec_conc, "macro_slope_post": float(B.mean()), "macro_slope_truth_logit": T.rec_macro}
print(json.dumps(out, indent=1, default=float)); json.dump(out, open("results/exp2.json", "w"), indent=1, default=float)
# PPC figure for recovery
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4)); ax[0].hist(y, 25, density=True, alpha=.6, label="held-out obs"); ax[0].hist(samp[:, :].ravel()[:200000], 40, density=True, alpha=.4, label="posterior predictive"); ax[0].legend(); ax[0].set_title("Recovery PPC (synthetic)")
ax[1].plot(taus, np.quantile(DF, .5, axis=0), "o-"); ax[1].fill_between(taus, *np.quantile(DF, [.05, .95], axis=0), alpha=.3); ax[1].plot(taus, out["DF_truth_riskneutral_lam0"], "k--"); ax[1].set(title="Posterior discount factors vs truth (dashed)", xlabel="maturity")
plt.tight_layout(); plt.savefig("figs/rec_rates_ppc.png", dpi=90)
