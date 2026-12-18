"""Streaming extraction of the public OSBAP monthly bond panel."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any


DEFAULT_OSBAP_SOURCE = (
    "hf://datasets/OpenBondAssetPricing/CorporateBonds/monthly/"
    "monthly_main/main_panel_2026.parquet"
)

_REQUIRED_COLUMNS = {
    "cusip",
    "permno",
    "date",
    "cs",
    "ret_vw",
    "dur",
    "tmt",
    "age",
    "size",
}
_OPTIONAL_COLUMNS = {
    "illiq": "amihud_illiq",
    "roll": "roll_spread",
    "tvol": "monthly_volume",
    "n_trades": "trade_count",
    "zero_days": "zero_trade_days",
}


def _iso_date(value: str, name: str) -> str:
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an ISO date (YYYY-MM-DD)") from exc
    if parsed.isoformat() != value:
        raise ValueError(f"{name} must be an ISO date (YYYY-MM-DD)")
    return parsed.isoformat()


def _sql_string(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _validate_source(source: str | Path) -> str:
    value = str(source)
    if value.startswith("hf://datasets/OpenBondAssetPricing/CorporateBonds/"):
        return value
    if "://" in value:
        raise ValueError("OSBAP source must be the documented Hugging Face dataset path or a local file")
    path = Path(value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"OSBAP parquet file does not exist: {path}")
    if path.suffix.lower() != ".parquet":
        raise ValueError("OSBAP source file must be Parquet")
    return str(path.resolve())


def _build_query(
    source: str,
    columns: set[str],
    start_date: str,
    end_date: str | None,
    min_maturity_years: float,
) -> tuple[str, list[str]]:
    optional = [column for column in _OPTIONAL_COLUMNS if column in columns]
    select = [
        "cusip",
        "SUBSTRING(CAST(cusip AS VARCHAR), 1, 6) AS issuer_cusip",
        "permno",
        "CAST(date AS DATE) AS obs_date",
        "cs AS credit_spread",
        "ret_vw AS bond_return",
        "dur AS duration",
        "tmt AS maturity_years",
        "age AS bond_age",
        "size AS issue_size",
        *[
            f"{column} AS {_OPTIONAL_COLUMNS[column]}"
            for column in optional
        ],
    ]
    predicates = [
        f"date >= DATE '{start_date}'",
        "cs IS NOT NULL",
        "cs > 0",
        f"tmt >= {min_maturity_years!r}",
    ]
    if end_date is not None:
        predicates.append(f"date < DATE '{end_date}'")
    query = (
        "SELECT "
        + ",\n       ".join(select)
        + f"\nFROM {_sql_string(source)}\nWHERE "
        + "\n  AND ".join(predicates)
    )
    return query, optional


def extract_osbap_monthly(
    output_path: str | Path,
    *,
    start_date: str = "2010-01-01",
    end_date: str | None = None,
    source: str | Path = DEFAULT_OSBAP_SOURCE,
    min_maturity_years: float = 1.0,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Stream OSBAP's monthly bond panel to Parquet or CSV with DuckDB.

    The Hugging Face URI follows the supplied OSBAP guide. No data are bundled
    or fetched until this function is explicitly run. ``end_date`` is exclusive.
    """
    import math

    if not math.isfinite(min_maturity_years) or min_maturity_years < 0:
        raise ValueError("min_maturity_years must be a finite non-negative number")
    start = _iso_date(start_date, "start_date")
    end = _iso_date(end_date, "end_date") if end_date is not None else None
    if end is not None and end <= start:
        raise ValueError("end_date must be later than start_date")

    source_path = _validate_source(source)
    destination = Path(output_path).expanduser()
    suffix = destination.suffix.lower()
    if suffix not in {".parquet", ".csv"}:
        raise ValueError("output_path must end in .parquet or .csv")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"output already exists: {destination}; choose another path or pass overwrite=True"
        )
    if not source_path.startswith("hf://") and Path(source_path).resolve() == destination.resolve():
        raise ValueError("output_path must differ from the local OSBAP source file")

    try:
        import duckdb
    except ImportError as exc:
        raise ImportError(
            "OSBAP extraction requires DuckDB; install the optional dependency "
            "with `pip install -e '.[osbap]'`."
        ) from exc

    connection = duckdb.connect(database=":memory:")
    try:
        # DuckDB's httpfs extension provides the remote Hugging Face Parquet reader.
        if source_path.startswith("hf://"):
            connection.execute("INSTALL httpfs")
            connection.execute("LOAD httpfs")
        description = connection.execute(
            f"DESCRIBE SELECT * FROM {_sql_string(source_path)}"
        ).fetchdf()
        available = set(description["column_name"].astype(str))
        missing = sorted(_REQUIRED_COLUMNS - available)
        if missing:
            raise ValueError(
                f"OSBAP source is missing required columns {missing}; "
                "inspect the dataset schema and select a compatible release"
            )
        query, optional = _build_query(
            source_path, available, start, end, float(min_maturity_years)
        )
        overwrite_option = ", OVERWRITE_OR_IGNORE true" if overwrite else ""
        copy_options = (
            f"(FORMAT PARQUET{overwrite_option})"
            if suffix == ".parquet"
            else f"(FORMAT CSV, HEADER{overwrite_option})"
        )
        copy_sql = (
            f"COPY ({query}) TO {_sql_string(destination.resolve())} "
            f"{copy_options}"
        )
        result = connection.execute(copy_sql).fetchone()
        rows_written = int(result[0]) if result else None
    finally:
        connection.close()

    return {
        "source": source_path,
        "output": str(destination.resolve()),
        "rows_written": rows_written,
        "start_date_inclusive": start,
        "end_date_exclusive": end,
        "optional_liquidity_columns": [_OPTIONAL_COLUMNS[c] for c in optional],
        "source_columns_without_liquidity": sorted(_REQUIRED_COLUMNS),
        "note": (
            "Bond-level monthly market features, not issuer default labels or "
            "proprietary ratings; validate release schema and data-use terms."
        ),
    }
