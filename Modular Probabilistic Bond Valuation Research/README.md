# Modular Probabilistic Bond Valuation — research prototype

Python 3.11+. From the repository root:

    cd "Modular Probabilistic Bond Valuation Research"
    pip install -e .
    pip install -r requirements.txt
    python -m pytest tests -q

Run experiments from this project directory; outputs are written under its `results/` folder:

    python -m bond_probabilistic.experiments.run_exp1_hazard
    python -m bond_probabilistic.experiments.run_exp3_pricing
    python -m bond_probabilistic.experiments.run_exp3b_sobol_and_real
    python -m bond_probabilistic.experiments.run_exp4_real --case-csv /path/to/predictors_case_level.csv --panel-csv /path/to/predictors_panel_long.csv

`run_exp3b_sobol_and_real` is standalone and writes its Sobol output to `results/exp3b_sobol.json`; it does not require `run_exp3_pricing` or a pre-existing results file.

## Extract bond-level OSBAP data
Install the optional DuckDB extractor and stream the monthly OSBAP panel directly from the public Hugging Face mirror:

    pip install -e ".[osbap]"
    python -m bond_probabilistic.experiments.extract_osbap --start-date 2010-01-01 --output data/osbap_monthly.parquet

The default source is the guide's `OpenBondAssetPricing/CorporateBonds/monthly/monthly_main/main_panel_2026.parquet`. Extraction runs only when invoked and writes a filtered Parquet file (or CSV if the output ends in `.csv`); it does not commit the downloaded data to the repository. Parquet is recommended to preserve identifier types; when loading CSV, read `cusip` and `issuer_cusip` as strings to preserve leading zeroes. `--end-date` is exclusive, and `--source` can point to a compatible local Parquet file or a later file in that same public dataset. The extractor checks the source schema, keeps available bond-level credit-spread, return, duration, maturity, age, size, and monthly liquidity fields, and reports which optional liquidity columns were present. It requires `cusip`, `permno`, `date`, `cs`, `ret_vw`, `dur`, `tmt`, `age`, and `size`; it filters to positive spreads and maturity of at least one year by default. Existing output files are preserved unless `--overwrite` is passed. Check the dataset's current terms and release schema before running; the public mirror omits proprietary ratings and some issuer identifiers. The exported panel is not a default-label dataset.

The real-data runner writes `results/exp4_real.json`; the supplied input extracts are not included. Outputs are descriptive and retain the evidence limitations below.

## Evidence boundary (read first)
* The supplied extract (1,218 bankruptcies; 12,651 panel rows) is **bankruptcy-only**. It cannot identify PD, prevalence,
  calibration, spreads or bond prices. Real-data code here is descriptive (audit, distress profile, leverage prior,
  Chapter-7-vs-11 filing-pathway association).
* PD, recovery, rates, pricing, wrong-way and Sobol results are on **synthetic data with known truth** and demonstrate
  code correctness / identification behaviour, not empirical performance.
* P->Q mapping: the risk-premium ratio `rp_ratio` is an input that must be estimated from traded prices. Historical PD is not the risk-neutral pricing intensity.

## Using OSBAP or other licensed bond data
The OSBAP guide identifies a public Hugging Face mirror; the extractor streams that source without requiring a licensed WRDS account. Obtain any additional restricted fields under their own access terms, check field definitions and permitted use, and do not infer missing ratings or identifiers. Daily observations should be aggregated to a documented instrument/date convention before mapping; resolve CUSIP/ticker mappings explicitly and preserve source timestamps and vintages.

Configure a `FieldMap` for each canonical table in `data/adapters.py` and use `load_csv_tables(directory, maps, filenames)` to load exports. Map actual publication/availability dates when provided; otherwise the issuer-panel adapter applies the explicitly configured lag assumption. Schema validation rejects null required fields, duplicate keys, invalid dates, and point-in-time violations. It cannot verify identifier quality, licensing, or vendor semantics.

`validation.backtests.label_forward_defaults` labels a calendar-month horizon, not the next observed row. It requires a complete follow-up window for non-default labels and leaves censored observations unlabeled. Use only a representative issuer universe with non-defaults and point-in-time features for PD estimation and out-of-time validation.

## Research references
The supplied `Corporate_Bond_Credit_Risk_OSBAP_Guide.pdf` and `Modular_Probabilistic_Bond_Valuation_Typeset_Edition.pdf` are stored alongside this project. The guide's bankruptcy-only sample can inform distress-conditioned recovery scenarios, not unconditional default rates. Results from it remain separate from OSBAP bond-price/spread validation.

Layout: data/ rates/ credit/ valuation/ composition/ inference/ validation/ uncertainty/ notebooks/ tests/ experiments/ results/ figures/
