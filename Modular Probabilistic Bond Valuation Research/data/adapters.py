"""Adapter layer: vendor extract -> canonical tables.

Contract: an adapter is configured by a FieldMap {canonical_name: vendor_column}. The user fills it
from their own data dictionary; we never guess vendor field names.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping
import numpy as np
import pandas as pd
from .schema import validate_table, TABLES


@dataclass
class FieldMap:
    """Maps canonical column -> vendor column, plus optional value transforms."""
    columns: Mapping[str, str]
    transforms: Mapping[str, Callable[[pd.Series], pd.Series]] = field(default_factory=dict)
    publication_lag_days: int = 90  # assumption for statements with no explicit release date

    def apply(self, raw: pd.DataFrame, table: str) -> pd.DataFrame:
        spec = TABLES[table]
        out = pd.DataFrame(index=raw.index)
        for canon, vendor in self.columns.items():
            if vendor not in raw.columns:
                raise KeyError(f"vendor column '{vendor}' (for '{canon}') not in extract")
            out[canon] = raw[vendor]
        for canon, fn in self.transforms.items():
            out[canon] = fn(out[canon])
        missing = [c for c in spec.required if c not in out.columns]
        if missing:
            raise KeyError(f"FieldMap does not provide required canonical columns: {missing}")
        return out.reset_index(drop=True)


class VendorAdapter:
    """Generic adapter. Subclass or instantiate with a FieldMap per canonical table."""

    def __init__(self, maps: Mapping[str, FieldMap]):
        self.maps = dict(maps)

    def load(self, raw_tables: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        out = {}
        for table, raw in raw_tables.items():
            df = self.maps[table].apply(raw, table)
            for c in df.columns:
                if c.endswith("_date"):
                    df[c] = pd.to_datetime(df[c], errors="coerce")
            if table == "issuer_panel" and "available_date" not in df:
                df["available_date"] = df["obs_date"] + pd.Timedelta(days=self.maps[table].publication_lag_days)
            out[table] = validate_table(df, table)
        return out


def normalise_rating(r: pd.Series) -> pd.Series:
    """Collapse notch-level ratings (e.g. 'BBB+', 'Baa2') to the canonical broad scale."""
    s = r.astype("string").str.strip().str.upper().str.replace(r"[+\-]|[123]$", "", regex=True)
    moody = {"AAA": "AAA", "AA": "AA", "A": "A", "BAA": "BBB", "BA": "BB", "B": "B", "CAA": "CCC", "CA": "CC_C", "C": "CC_C"}
    s = s.replace(moody)
    return s.where(s.isin(["AAA", "AA", "A", "BBB", "BB", "B", "CCC", "CC_C", "D", "NR"]), "NR")


# ---------------------------------------------------------------------------------------------
# Adapter for the files supplied for this study (LoPucki-derived, default-only, pre-bankruptcy)
# ---------------------------------------------------------------------------------------------
class LoPuckiPredictorAdapter:
    """Reads predictors_panel_long.csv / predictors_case_level.csv into the canonical issuer_panel.

    Every row is a default case. Rows are flagged `is_imputed` when data_source is 'extrapolated' or
    'simulated' - these must NOT be treated as observed fundamentals.
    """

    def __init__(self, panel_csv: str | Path, case_csv: str | Path | None = None, lag_days: int = 90):
        self.panel_csv, self.case_csv, self.lag = Path(panel_csv), case_csv, lag_days

    def issuer_panel(self, real_only: bool = False) -> pd.DataFrame:
        p = pd.read_csv(self.panel_csv, low_memory=False, parse_dates=["datadate", "date_filed_dt"])
        out = pd.DataFrame({
            "issuer_id": p["gvkey"].astype(str), "case_id": p["primary_key"].astype(str),
            "obs_date": p["datadate"],
            "available_date": p["datadate"] + pd.Timedelta(days=self.lag),
            "sector": p["sic_division"].str[0],
            "country": "US",
            "total_assets": p["at"], "total_liabilities": p["lt"], "sales": p["sale"],
            "ebit": p["ebit"], "net_income": p["ib"], "interest_expense": p["xint"],
            "operating_cash_flow": p["oancf"],
            "default_date": p["date_filed_dt"], "censor_date": p["date_filed_dt"],
            "years_before_filing": p["years_before_filing"],
            "chapter": p["chapter"].astype(str),
            "is_imputed": p["data_source"].isin(["extrapolated", "simulated"]),
        })
        # Point-in-time guard: statement must be public before the petition date.
        out = out[out["available_date"] < out["default_date"]].copy()
        # Duplicate (firm, date) keys arise when one firm maps to several cases: prefer observed over imputed rows.
        n0 = len(out); out = out.sort_values(["issuer_id", "obs_date", "is_imputed"]).drop_duplicates(["issuer_id", "obs_date"], keep="first")
        out.attrs["duplicates_resolved"] = n0 - len(out)
        if real_only:
            out = out[~out["is_imputed"]]
        return validate_table(out.reset_index(drop=True), "issuer_panel")
