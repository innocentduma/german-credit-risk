# Tableau Implementation Guide (Substitute for .twb / .twbx)

**Environment limitation:** Tableau Desktop and Tableau Public were not available in the build environment that produced this package. Binary workbook files (`.twb`, `.twbx`) therefore cannot be generated here.

This guide enables you to recreate a production-grade Tableau workbook in minutes.

## 1. Data connection

1. Open Tableau Public or Tableau Desktop.
2. Connect to Text file → `tips_prepared.csv` (recommended) or `tips.csv`.
3. Confirm 243 rows (or 244 if using the raw file with the duplicate).

## 2. Required calculated fields

| Name | Formula | Notes |
|------|---------|-------|
| Tip Percentage | `[tip] / [total_bill] * 100` | Transaction-level |
| Tip per Person | `[tip] / [size]` | |
| Bill per Person | `[total_bill] / [size]` | Optional |
| Total Revenue | `SUM([total_bill])` | |
| Total Tips | `SUM([tip])` | |
| Weighted Tip Percentage | `SUM([tip]) / SUM([total_bill]) * 100` | Preferred overall rate |
| Average Transaction Value | `AVG([total_bill])` | |
| Average Tip | `AVG([tip])` | |
| Average Tip Percentage (txn) | `AVG([Tip Percentage])` | Differs from Weighted |
| Average Party Size | `AVG([size])` | |
| Number of Transactions | `COUNT([total_bill])` or `SUM(1)` | |
| Total Guests | `SUM([size])` | |

**Critical distinction:** Always show both Weighted Tip Percentage and Average Tip Percentage (txn) on executive views and document the difference.

## 3. Suggested dashboard structure

### Dashboard 1 – Executive Intelligence
- KPI cards (8–9 metrics from the table above)
- Bar: Revenue by Day (with dual-axis Avg Tip %)
- Bar: Revenue / Avg Tip / Avg Tip % by Time
- Histogram or box: Tip Percentage distribution
- Bar: Revenue by Party Size
- Dynamic insight text (using Tableau captions or annotations with FIXED LODs if desired)

### Dashboard 2 – EDA
- Scatter: total_bill vs tip (colour by time, trend line)
- Scatter: total_bill vs Tip Percentage (colour by size)
- Box / Violin: Tip Percentage by Day, by Smoker, by Time
- Correlation matrix (via calculated pairwise measures or external image)
- Filters: Day, Time, Smoker, Sex, Size, Tip Percentage range, Bill range

### Dashboard 3 – Statistical Inference
- Because Tableau does not natively run Kruskal-Wallis or Welch tests with full reporting, embed the results from `analysis_results.json` or the PDF as text / annotations, or use Tableau’s Analytics pane for basic comparison confidence intervals / reference lines.
- Display the pre-computed p-values, effect sizes, and interpretations from the Python pipeline.

### Dashboard 4–6 – Regression / Causal / Predictive
- Scatter + trend for Model A visual.
- Parameter-driven scenario: user inputs bill, size, day, time → predicted tip (requires Tableau + Python/R integration or pre-scored data).
- For full causal and ML diagnostics, point users to the HTML dashboard and Jupyter notebook; do not claim Tableau calculated fields implement validated causal estimators.

## 4. Packaging

- File → Export Packaged Workbook → `.twbx` (embeds the CSV).
- Also keep a `.twb` for version control if using Tableau Server / Cloud with published data sources.

## 5. Validation checklist

- [ ] Weighted Tip % ≈ 15.15% on full data
- [ ] n = 243 after excluding the duplicate
- [ ] Filters affect all relevant sheets
- [ ] KPI definitions match the README
- [ ] No causal language on observational associations
- [ ] Sex variable is not labelled as “server gender of tip recipient”

Once built, the Tableau workbook and the provided HTML dashboard will form complementary views of the same rigorous analysis.
