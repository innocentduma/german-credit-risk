# Restaurant Tips – Enterprise Analytics Platform

Production-grade analytics deliverable covering descriptive, exploratory, inferential, econometric, causal-framework, predictive, and prescriptive analysis of the classic restaurant tips dataset.

## Data Source

- Original: [seaborn tips.csv](https://raw.githubusercontent.com/mwaskom/seaborn-data/master/tips.csv)
- Local copy: `tips.csv` / `tips_prepared.csv` (1 exact duplicate removed; derived columns added)
- n = 243 transactions after deduplication
- Variables: `total_bill`, `tip`, `sex`, `smoker`, `day`, `time`, `size`
- Derived: `tip_pct` = tip / total_bill × 100, `tip_per_person` = tip / size, `bill_per_person`

**Important caveats**

- Observational data only; no randomised treatment, no server IDs, no customer IDs, no service-quality scores.
- The `sex` variable is a recorded category associated with the party/transaction; it must **not** be interpreted as identifying the person who received the tip.
- Do not treat adjusted associations as proven causal effects.

## Deliverables

| File | Description |
|------|-------------|
| `Restaurant_Tips_Interactive_Analytics.html` | Self-contained interactive dashboard (Plotly). Open in any modern browser. |
| `Restaurant_Tips_EDA_Report.html` | Same comprehensive report (EDA + inference + models + recommendations). |
| `Restaurant_Tips_Predictive_Models.ipynb` | Reproducible Jupyter notebook for statistical tests, regressions, and ML models. |
| `analyze_tips.py` | Full analysis pipeline that produces `analysis_results.json`. |
| `build_dashboard.py` | Rebuilds the HTML dashboard from the JSON + prepared CSV. |
| `analysis_results.json` | Machine-readable results (KPIs, tests, model metrics, recommendations). |
| `tips_prepared.csv` | Analysis-ready data with derived fields. |
| `requirements.txt` | Python dependencies. |
| `README.md` | This file. |

### Tableau workbooks (limitation disclosure)

**Tableau Desktop / Tableau Public is not available in the build environment.** Consequently, binary `.twb` / `.twbx` files were **not** generated.

To create an equivalent Tableau workbook:

1. Open Tableau Public or Tableau Desktop.
2. Connect to `tips_prepared.csv` (or the original `tips.csv`).
3. Create calculated fields:
   - `Tip Percentage` = `[tip] / [total_bill] * 100`
   - `Tip per Person` = `[tip] / [size]`
   - `Total Revenue` = `SUM([total_bill])`
   - `Total Tips` = `SUM([tip])`
   - `Weighted Tip Percentage` = `SUM([tip]) / SUM([total_bill]) * 100`
   - `Average Transaction Value` = `AVG([total_bill])`
   - `Average Tip` = `AVG([tip])`
   - `Average Party Size` = `AVG([size])`
4. Build dashboards following the section structure of the HTML report (Executive KPIs, EDA, etc.).
5. Save as `.twb` and package as `.twbx` (Embed the CSV).

The HTML dashboard already implements the full analytical content that would populate those Tableau views.

## How to use the HTML dashboard

1. Open `Restaurant_Tips_Interactive_Analytics.html` in Chrome, Firefox, Edge, or Safari.
2. No server required; all charts are client-side Plotly.
3. Navigate via the top menu (Executive → EDA → Inference → Regression → Causal → Predictive → Recommendations → Methodology).

## How to reproduce the statistical analysis

```bash
# Optional: create a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -r requirements.txt

# Run the full pipeline
python analyze_tips.py

# Rebuild the HTML dashboard
python build_dashboard.py

# Or open the notebook
jupyter notebook Restaurant_Tips_Predictive_Models.ipynb
```

All random processes use `SEED = 42`.

## Analytical modules covered

1. **Executive Intelligence** – KPIs (including weighted vs transaction-level tip %), revenue/tip by day and time, party-size contribution, automatic insights.
2. **EDA** – Univariate (mean, median, skew, kurtosis, IQR), bivariate (scatter + OLS, box/violin), correlation matrix, outlier diagnostics (IQR + z-score) and influence check.
3. **Statistical Inference** – Kruskal-Wallis / ANOVA (weekday), Welch t + Mann-Whitney (lunch/dinner, smoker, sex category), Spearman (party size), Holm-Bonferroni multiplicity correction, effect sizes.
4. **Econometric models** – Simple & multiple OLS, HC3 robust SE, residual heteroskedasticity check (Breusch-Pagan), R² / Adj. R².
5. **Causal framework** – Explicit DAG assumptions, adjusted regression, illustrative IPW sketch, **clear statement of insufficient evidence for causal claims**.
6. **Predictive ML** – Baselines, Linear/Ridge/Lasso, Random Forest, Gradient Boosting, HistGradientBoosting for tip amount & tip %; Logistic / RF / GB classifiers for high-tip (median threshold); test-set MAE, RMSE, R², Accuracy, F1, ROC-AUC; permutation / RF importance.
7. **Business recommendations** – Prioritised table with evidence, impact framing, confidence, and actionable recommendations (no invented financial savings).

## Methodological limitations (summary)

- Small observational sample (n=243).
- No longitudinal customer or server identifiers.
- Unmeasured confounding highly plausible (service quality, income, occasion, promotions).
- Predictive feature importance is not causal importance.
- Extreme tip percentages exist; median and trimmed means are more robust for monitoring.

## License / attribution

Dataset: public seaborn tips data (originally from Bryant & Smith, Practical Data Analysis, 1995).  
Analysis code and dashboard: provided for the present request.
