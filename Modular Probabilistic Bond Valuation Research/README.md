# bond_probabilistic — modular probabilistic bond valuation (research prototype)

Python 3.11+. From the directory that CONTAINS this folder:

    pip install -r bond_probabilistic/requirements.txt
    python -m pytest bond_probabilistic/tests -q          # 28 tests: pricing identities, no-arbitrage, reproducibility
    python -m bond_probabilistic.experiments.run_exp1_hazard   # also run_exp2_rates_recovery, run_exp3_pricing, run_exp3b_sobol_and_real (writes ./results, ./figs)
    jupyter nbconvert --to notebook --execute --inplace bond_probabilistic/notebooks/0*.ipynb

## Evidence boundary (read first)
* The supplied extract (1,218 bankruptcies; 12,651 panel rows) is **bankruptcy-only**. It cannot identify PD, prevalence,
  calibration, spreads or bond prices. Real-data code here is descriptive (audit, distress profile, leverage prior,
  Chapter-7-vs-11 filing-pathway association).
* PD, recovery, rates, pricing, wrong-way and Sobol results are on **synthetic data with known truth** and demonstrate
  code correctness / identification behaviour, not empirical performance.
* P->Q mapping: the risk-premium ratio `rp_ratio` is an input that must be estimated from traded prices.

## Swapping synthetic for real
Fill a `FieldMap` per canonical table (`data/adapters.py`), build `VendorAdapter`, call `.load(raw_tables)`;
`validate_table` enforces required fields, key uniqueness and `available_date >= obs_date`.
No vendor field names are hard-coded.

Layout: data/ rates/ credit/ valuation/ composition/ inference/ validation/ uncertainty/ notebooks/ tests/ experiments/ results/ figures/
