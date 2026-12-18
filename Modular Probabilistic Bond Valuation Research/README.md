# Modular Probabilistic Bond Valuation — research prototype

Python 3.11+. From the repository root:

    cd "Modular Probabilistic Bond Valuation Research"
    pip install -e .
    pip install -r requirements.txt
    python -m pytest tests -q

Run experiments from this project directory; outputs are written under its `results/` folder:

    python -m bond_probabilistic.experiments.run_exp1_hazard
    python -m bond_probabilistic.experiments.run_exp3b_sobol_and_real
    python -m bond_probabilistic.experiments.run_exp4_real --case-csv /path/to/predictors_case_level.csv --panel-csv /path/to/predictors_panel_long.csv

The real-data runner writes `results/exp4_real.json`; the supplied input extracts are not included. Outputs are descriptive and retain the evidence limitations below.

## Evidence boundary (read first)
* The supplied extract (1,218 bankruptcies; 12,651 panel rows) is **bankruptcy-only**. It cannot identify PD, prevalence,
  calibration, spreads or bond prices. Real-data code here is descriptive (audit, distress profile, leverage prior,
  Chapter-7-vs-11 filing-pathway association).
* PD, recovery, rates, pricing, wrong-way and Sobol results are on **synthetic data with known truth** and demonstrate
  code correctness / identification behaviour, not empirical performance.
* P->Q mapping: the risk-premium ratio `rp_ratio` is an input that must be estimated from traded prices. Historical PD is not the risk-neutral pricing intensity.

## Using OSBAP or other licensed bond data
The OSBAP guide describes a workflow and data source; it is **not the OSBAP bond-level dataset**. Obtain the data under its own access terms, check field definitions and permitted use, and do not infer missing ratings or identifiers. Daily observations should be aggregated to a documented instrument/date convention before mapping; resolve CUSIP/ticker mappings explicitly and preserve source timestamps and vintages.

Configure a `FieldMap` for each canonical table in `data/adapters.py` and use `load_csv_tables(directory, maps, filenames)` to load exports. Map actual publication/availability dates when provided; otherwise the issuer-panel adapter applies the explicitly configured lag assumption. Schema validation rejects null required fields, duplicate keys, invalid dates, and point-in-time violations. It cannot verify identifier quality, licensing, or vendor semantics.

`validation.backtests.label_forward_defaults` labels a calendar-month horizon, not the next observed row. It requires a complete follow-up window for non-default labels and leaves censored observations unlabeled. Use only a representative issuer universe with non-defaults and point-in-time features for PD estimation and out-of-time validation.

## Research references
The supplied `Corporate_Bond_Credit_Risk_OSBAP_Guide.pdf` and `Modular_Probabilistic_Bond_Valuation_Typeset_Edition.pdf` are stored alongside this project. The guide's bankruptcy-only sample can inform distress-conditioned recovery scenarios, not unconditional default rates. Results from it remain separate from OSBAP bond-price/spread validation.

Layout: data/ rates/ credit/ valuation/ composition/ inference/ validation/ uncertainty/ notebooks/ tests/ experiments/ results/ figures/
