import json
import numpy as np
from pathlib import Path
from bond_probabilistic.valuation.bond_pricer import BondSpec, CreditRatesParams, price_bond
from bond_probabilistic.rates.affine import Vasicek
from bond_probabilistic.uncertainty.sensitivity import sobol_indices
RESULTS = Path(__file__).resolve().parents[1] / "results"
RESULTS.mkdir(exist_ok=True)
Q = Vasicek(0.35, 0.035, 0.011); spec = BondSpec(maturity=5, coupon=0.06, freq=2)
names = ["lam0", "rec_mean", "r0", "rho", "sigma_x"]; bnds = np.array([[0.01, 0.06], [0.2, 0.6], [0.01, 0.05], [-0.6, 0.6], [0.2, 0.6]])
f = lambda X: np.array([price_bond(spec, CreditRatesParams(rates=Q, r0=x[2], lam0=x[0], rec_mean=x[1], rho=x[3], sigma_x=x[4], rec_gamma=0.4), n_paths=1500, seed=21)["price"] for x in X])
S = sobol_indices(f, bnds, 1500, seed=2); res = {"sobol": {"names": names, "S1": S["S1"].tolist(), "ST": S["ST"].tolist()}}; print(res)
with (RESULTS / "exp3.json").open() as f:
    e = json.load(f)
e["sobol"] = res["sobol"]
with (RESULTS / "exp3.json").open("w") as f:
    json.dump(e, f, indent=1)
