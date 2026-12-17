"""Audit of the supplied bankruptcy-only extract: lineage, point-in-time, ratio reconciliation, distress profile.
Everything here is DESCRIPTIVE of a sample conditioned on bankruptcy; none of it estimates a default probability."""
from __future__ import annotations
import numpy as np, pandas as pd


def audit(case: pd.DataFrame, panel: pd.DataFrame) -> dict:
    f = pd.to_datetime(case["date_filed"]); d1 = pd.to_datetime(case["datadate_fy1"])
    out = {"n_cases": len(case), "n_panel_rows": len(panel), "n_firms": int(panel["gvkey"].nunique()),
           "chapters": case["chapter"].astype(str).value_counts().to_dict(),
           "fy_sources": {k: case[f"data_source_{k}"].value_counts().to_dict() for k in ("fy1", "fy2", "fy3")},
           "fy1_after_filing": int((d1 > f).sum()),
           "panel_after_filing": int((pd.to_datetime(panel["date"]) > pd.to_datetime(panel["date_filed_dt"])).sum()),
           "filing_range": (str(f.min().date()), str(f.max().date()))}
    rec = {"leverage_fy1": case.lt_fy1 / case.at_fy1, "roa_fy1": case.ib_fy1 / case.at_fy1,
           "ebit_ta_fy1": case.ebit_fy1 / case.at_fy1, "sale_ta_fy1": case.sale_fy1 / case.at_fy1,
           "int_coverage_fy1": case.ebit_fy1 / case.xint_fy1.replace(0, np.nan)}
    out["ratio_max_abs_diff"] = {k: float((v - case[k]).abs().max()) for k, v in rec.items()}
    return out


def distress_profile(case: pd.DataFrame) -> pd.DataFrame:
    """fy1 medians by SIC division among bankrupt firms (n>=25 only)."""
    g = case.groupby("sic_division").agg(n=("primary_key", "size"), z_med=("altman_z_fy1", "median"),
                                          lev_med=("leverage_fy1", "median"), roa_med=("roa_fy1", "median"))
    return g[g.n >= 25]


def empirical_leverage_prior(case: pd.DataFrame) -> dict[str, float]:
    """Distress-state calibration input for the waterfall module: distribution of liabilities/assets one year pre-filing.
    This is the *conditional-on-bankruptcy* claim-to-asset ratio, appropriate as a scenario prior for distressed waterfalls
    (not for unconditional leverage)."""
    x = case["leverage_fy1"].replace([np.inf, -np.inf], np.nan).dropna().clip(0, 3)
    return {"median": float(x.median()), "q10": float(x.quantile(.1)), "q90": float(x.quantile(.9)), "mean": float(x.mean())}
