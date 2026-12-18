"""Extract OSBAP monthly bond-level credit and liquidity features."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from bond_probabilistic.data.osbap import DEFAULT_OSBAP_SOURCE, extract_osbap_monthly


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/osbap_monthly.parquet"))
    parser.add_argument("--start-date", default="2010-01-01")
    parser.add_argument("--end-date", help="Exclusive upper date bound (YYYY-MM-DD)")
    parser.add_argument("--source", default=DEFAULT_OSBAP_SOURCE)
    parser.add_argument("--min-maturity-years", type=float, default=1.0)
    parser.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    args = parser.parse_args()
    result = extract_osbap_monthly(
        args.output,
        start_date=args.start_date,
        end_date=args.end_date,
        source=args.source,
        min_maturity_years=args.min_maturity_years,
        overwrite=args.overwrite,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
