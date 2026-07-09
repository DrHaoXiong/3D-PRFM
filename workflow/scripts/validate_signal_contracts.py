#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from rpfm.contracts import SCHEMA_VERSION, TABLE_CONTRACTS
from rpfm.runtime import sha256_file


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-loci", type=int, default=30)
    args = parser.parse_args()
    paths = {
        "signal_alpha": args.contract_root / "signal_alpha.parquet",
        "signal_qc": args.contract_root / "signal_qc.parquet",
        "lambda_stability": args.contract_root / "lambda_stability.parquet",
        "finemap_signal_contract": args.contract_root / "finemap_signal_contract.parquet",
    }
    checks: dict[str, bool] = {}
    for table_name, path in paths.items():
        schema = pq.read_schema(path)
        metadata = schema.metadata or {}
        checks[f"{table_name}_schema_version"] = (
            metadata.get(b"rpfm_schema_version", b"").decode() == SCHEMA_VERSION
        )
        checks[f"{table_name}_required_columns"] = set(TABLE_CONTRACTS[table_name]).issubset(
            schema.names
        )
    alpha = pd.read_parquet(paths["signal_alpha"])
    qc = pd.read_parquet(paths["signal_qc"])
    stability = pd.read_parquet(paths["lambda_stability"])
    flat = pd.read_parquet(paths["finemap_signal_contract"])
    original_mass = alpha.groupby("signal_id").alpha_raw.sum()
    passed_ids = set(qc.loc[qc.signal_qc_status == "PASS", "signal_id"])
    normalized_mass = (
        alpha.loc[alpha.signal_id.isin(passed_ids)]
        .groupby("signal_id")
        .alpha_retained_norm.sum()
    )
    retained_from_rows = (
        alpha.loc[alpha.variant_qc_status == "PASS"]
        .groupby("signal_id")
        .alpha_raw.sum()
    )
    retained_reported = qc.set_index("signal_id").retained_alpha_mass
    checks.update(
        {
            "expected_locus_count": qc.locus_id.nunique() == args.expected_loci,
            "alpha_primary_key_unique": not alpha.duplicated(
                ["run_id", "ld_reference_id", "locus_id", "signal_id", "variant_id_grch38"]
            ).any(),
            "signal_primary_key_unique": not qc.duplicated(
                ["run_id", "ld_reference_id", "locus_id", "signal_id"]
            ).any(),
            "alpha_original_mass": bool(((original_mass - 1.0).abs() <= 1e-6).all()),
            "retained_mass_recomputed": bool(
                ((retained_from_rows - retained_reported.loc[retained_from_rows.index]).abs() <= 1e-12).all()
            ),
            "passed_signal_normalized_mass": bool(
                ((normalized_mass - 1.0).abs() <= 1e-12).all()
            ),
            "passed_signal_has_cs": bool(
                qc.loc[qc.signal_qc_status == "PASS", "cs_id"].notna().all()
            ),
            "passed_signal_purity": bool(
                (qc.loc[qc.signal_qc_status == "PASS", "cs_purity"] >= 0.50).all()
            ),
            "lambda_grid_complete": bool(stability.grid_complete.all()),
            "lambda_signals_matched": bool(stability.matched.all()),
            "lambda_fits_converged": bool(stability.comparison_converged.all()),
            "flat_row_count_matches_alpha": len(flat) == len(alpha),
        }
    )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "passed": all(checks.values()),
        "checks": checks,
        "counts": {
            "loci": int(qc.locus_id.nunique()),
            "signals": len(qc),
            "passed_signals": len(passed_ids),
            "excluded_signals": int((qc.signal_qc_status != "PASS").sum()),
            "alpha_rows": len(alpha),
            "lambda_stability_rows": len(stability),
        },
        "maximum_errors": {
            "alpha_original_mass": float((original_mass - 1.0).abs().max()),
            "retained_mass": float(
                (retained_from_rows - retained_reported.loc[retained_from_rows.index]).abs().max()
            ),
            "normalized_mass": float((normalized_mass - 1.0).abs().max()),
        },
        "files": {
            name: {"path": str(path), "sha256": sha256_file(path)}
            for name, path in paths.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0 if payload["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
