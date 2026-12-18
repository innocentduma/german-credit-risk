"""Descriptive analysis of the supplied bankruptcy-only research extract."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import arviz as az

from bond_probabilistic.data.adapters import LoPuckiPredictorAdapter
from bond_probabilistic.inference.bayesian_models import fit_filing_pathway
from bond_probabilistic.validation.real_data_audit import (
    audit,
    distress_profile,
    empirical_leverage_prior,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-csv", type=Path, required=True)
    parser.add_argument("--panel-csv", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results/exp4_real.json",
    )
    parser.add_argument("--draws", type=int, default=500)
    parser.add_argument("--tune", type=int, default=600)
    parser.add_argument("--chains", type=int, default=2)
    args = parser.parse_args()
    if args.draws <= 0 or args.tune < 0 or args.chains <= 0:
        parser.error("--draws and --chains must be positive; --tune must be non-negative")

    case = pd.read_csv(args.case_csv, low_memory=False)
    panel = pd.read_csv(args.panel_csv, low_memory=False)
    summary = audit(case, panel)
    profile = distress_profile(case)
    adapter = LoPuckiPredictorAdapter(args.panel_csv)
    canonical = adapter.issuer_panel()
    observed = adapter.issuer_panel(real_only=True)
    idata, features, n_chapter_7, n_cases = fit_filing_pathway(
        case, args.draws, args.tune, args.chains, 0
    )
    diagnostics = az.summary(idata, var_names=["a", "b"]).round(3)
    pathway = {
        "features": features,
        "n_chapter_7": n_chapter_7,
        "n_cases": n_cases,
        "parameter_summary": diagnostics.to_dict(),
        "max_rhat": float(diagnostics["r_hat"].max()),
        "min_ess_bulk": float(diagnostics["ess_bulk"].min()),
        "divergences": int(idata.sample_stats["diverging"].sum()),
    }

    result = {
        "evidence_scope": "descriptive bankruptcy-conditioned sample; not a PD or bond-price validation set",
        "audit": summary,
        "distress_profile": profile.round(4).reset_index().to_dict("records"),
        "distress_leverage_prior": empirical_leverage_prior(case),
        "panel_adapter": {
            "duplicates_resolved": int(canonical.attrs.get("duplicates_resolved", 0)),
            "point_in_time_rows": len(canonical),
            "observed_fundamental_rows": len(observed),
            "imputed_share": float(canonical["is_imputed"].mean()) if len(canonical) else None,
            "dropped_as_not_point_in_time": int(len(panel) - len(canonical)),
        },
        "filing_pathway_model": pathway,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(f"Wrote descriptive bankruptcy-sample analysis to {args.output}")
    print("This output does not estimate default probability or validate bond prices.")


if __name__ == "__main__":
    main()
