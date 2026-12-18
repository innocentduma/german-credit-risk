"""Canonical internal schema. Vendor extracts are mapped INTO these tables by adapters.

No vendor field names appear here: the schema is ours; adapters own the mapping.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import pandas as pd

SENIORITY = ["senior_secured", "senior_unsecured", "subordinated", "junior_subordinated", "equity"]
RATING_SCALE = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC", "CC_C", "D", "NR"]


@dataclass(frozen=True)
class TableSpec:
    name: str
    required: tuple[str, ...]
    optional: tuple[str, ...] = ()
    key: tuple[str, ...] = ()
    doc: str = ""


TABLES: dict[str, TableSpec] = {
    "issuer_panel": TableSpec(
        "issuer_panel",
        required=("issuer_id", "obs_date", "available_date", "sector", "country"),
        optional=("rating_pit", "default_flag_next_12m", "default_date", "censor_date",
                  "total_assets", "total_liabilities", "sales", "ebit", "net_income", "interest_expense",
                  "operating_cash_flow", "equity_mkt_cap", "equity_vol", "is_imputed", "currency"),
        key=("issuer_id", "obs_date"),
        doc="One row per issuer x observation date. `available_date` is when the row became public (point-in-time).",
    ),
    "instruments": TableSpec(
        "instruments",
        required=("instrument_id", "issuer_id", "seniority", "issue_date", "maturity_date", "coupon", "currency"),
        optional=("coupon_type", "frequency", "face", "callable", "call_schedule", "putable", "sinking_fund", "secured_flag"),
        key=("instrument_id",),
    ),
    "prices": TableSpec(
        "prices",
        required=("instrument_id", "obs_date", "price"),
        optional=("spread_oas", "volume", "n_trades", "days_since_last_trade", "is_stale"),
        key=("instrument_id", "obs_date"),
    ),
    "defaults": TableSpec(
        "defaults",
        required=("issuer_id", "default_date", "default_type"),
        optional=("emergence_date", "resolution_type"),
        key=("issuer_id", "default_date"),
    ),
    "recoveries": TableSpec(
        "recoveries",
        required=("instrument_id", "default_date", "recovery_pct_face", "recovery_basis"),
        optional=("recovery_date", "recovery_timing_flag", "emergence_date", "n_obs_prices"),
        key=("instrument_id", "default_date"),
        doc="recovery_basis in {'trading_30d','ultimate_pv','ultimate_nominal'}; timing_flag in {'observed','imputed','unknown'}.",
    ),
    "macro": TableSpec(
        "macro",
        required=("series", "obs_date", "available_date", "value"),
        optional=("vintage",),
        key=("series", "obs_date", "vintage"),
    ),
}


class SchemaError(ValueError):
    pass


def validate_table(df: pd.DataFrame, table: str, check_pit: bool = True) -> pd.DataFrame:
    """Validate required columns, key uniqueness and point-in-time ordering."""
    spec = TABLES[table]
    missing = [c for c in spec.required if c not in df.columns]
    if missing:
        raise SchemaError(f"{table}: missing required columns {missing}")
    null_required = [c for c in spec.required if df[c].isna().any()]
    if null_required:
        raise SchemaError(f"{table}: null values in required columns {null_required}")
    if spec.key:
        null_keys = [c for c in spec.key if c in df.columns and df[c].isna().any()]
        if null_keys:
            raise SchemaError(f"{table}: null values in key columns {null_keys}")
    if spec.key and all(k in df.columns for k in spec.key) and df.duplicated(list(spec.key)).any():
        raise SchemaError(f"{table}: duplicate keys on {spec.key}")
    if check_pit and "available_date" in df.columns:
        obs = "obs_date"
        if obs in df.columns:
            available = pd.to_datetime(df["available_date"], errors="coerce")
            observed = pd.to_datetime(df[obs], errors="coerce")
            if available.isna().any() or observed.isna().any():
                raise SchemaError(f"{table}: invalid or missing observation/availability dates")
            if (available < observed).any():
                raise SchemaError(f"{table}: available_date earlier than obs_date (look-ahead leak in adapter)")
    if table == "recoveries" and ((df["recovery_pct_face"] < 0) | (df["recovery_pct_face"] > 3)).any():
        raise SchemaError("recoveries: recovery_pct_face outside [0, 3]; check units (fraction of face, not percent)")
    return df
