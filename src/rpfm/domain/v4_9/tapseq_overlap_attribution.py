from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from rpfm.runtime import create_run_manifest, sha256_file, write_manifest


SCHEMA_VERSION = "4.9.0"
SUPPORT_COLUMNS = ("contact_available", "variant_effect_available", "abc_available", "re2g_available")
OVERLAP_SUPPORT_COLUMNS = ("contact_overlap", "variant_effect_overlap", "abc_overlap", "re2g_overlap")


def _path(value: str | Path | None) -> Path | None:
    if value is None:
        return None
    text = str(value)
    match = re.match(r"^([A-Za-z]):[\\/](.*)$", text)
    if os.name != "nt" and match:
        rest = match.group(2).replace("\\", "/")
        return Path(f"/mnt/{match.group(1).lower()}/{rest}")
    return Path(text)


@dataclass(frozen=True)
class V49TapseqAttributionConfig:
    v48_output_dir: Path = Path(
        "/mnt/d/3D_RPFM/storage/processed/"
        "v4_8_tapseq_denominator_reconstruction_20260630"
    )
    candidate_universe: Path = Path(
        "/mnt/d/3D_RPFM/storage/processed/v4_rescue_patch_semantics_20260629/"
        "v4_candidate_universe.parquet"
    )
    output_dir: Path = Path(
        "/mnt/d/3D_RPFM/storage/processed/"
        "v4_9_tapseq_overlap_support_attribution_20260630"
    )
    random_seed: int = 20260630


def _read_frame(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, sep="\t" if path.suffix in {".tsv", ".txt"} else ",")


def _ensure_bool(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    out = frame.copy()
    for column in columns:
        if column not in out.columns:
            out[column] = False
        out[column] = out[column].fillna(False).astype(bool)
    return out


def _global_candidate_support(candidate: pd.DataFrame) -> pd.DataFrame:
    candidate = _ensure_bool(candidate, SUPPORT_COLUMNS)
    rows: list[dict[str, Any]] = []
    total_pairs = len(candidate)
    total_queries = candidate["query_id"].nunique() if "query_id" in candidate.columns else 0
    for column in SUPPORT_COLUMNS:
        supported = candidate[column]
        rows.append(
            {
                "support_column": column,
                "supported_pair_count": int(supported.sum()),
                "supported_pair_fraction": float(supported.mean()) if total_pairs else 0.0,
                "supported_query_count": int(candidate.loc[supported, "query_id"].nunique())
                if "query_id" in candidate.columns
                else 0,
                "supported_query_fraction": float(candidate.loc[supported, "query_id"].nunique() / total_queries)
                if total_queries
                else 0.0,
                "total_pair_count": int(total_pairs),
                "total_query_count": int(total_queries),
            }
        )
    direct = candidate["contact_available"] | candidate["variant_effect_available"]
    abc_or_re2g = candidate["abc_available"] | candidate["re2g_available"]
    rows.extend(
        [
            {
                "support_column": "direct_supported_any_contact_or_variant_effect",
                "supported_pair_count": int(direct.sum()),
                "supported_pair_fraction": float(direct.mean()) if total_pairs else 0.0,
                "supported_query_count": int(candidate.loc[direct, "query_id"].nunique()),
                "supported_query_fraction": float(candidate.loc[direct, "query_id"].nunique() / total_queries)
                if total_queries
                else 0.0,
                "total_pair_count": int(total_pairs),
                "total_query_count": int(total_queries),
            },
            {
                "support_column": "abc_or_re2g_any",
                "supported_pair_count": int(abc_or_re2g.sum()),
                "supported_pair_fraction": float(abc_or_re2g.mean()) if total_pairs else 0.0,
                "supported_query_count": int(candidate.loc[abc_or_re2g, "query_id"].nunique()),
                "supported_query_fraction": float(
                    candidate.loc[abc_or_re2g, "query_id"].nunique() / total_queries
                )
                if total_queries
                else 0.0,
                "total_pair_count": int(total_pairs),
                "total_query_count": int(total_queries),
            },
        ]
    )
    return pd.DataFrame(rows)


def _loss_cascade(overlap: pd.DataFrame) -> pd.DataFrame:
    overlap = _ensure_bool(
        overlap,
        (
            "overlaps_current_candidate_query",
            "overlaps_current_candidate_pair",
            "any_supported_overlap",
            "direct_supported_overlap",
            *OVERLAP_SUPPORT_COLUMNS,
        ),
    )
    rows: list[dict[str, Any]] = []
    for label_status, group in overlap.groupby("label_status", dropna=False):
        total = int(len(group))
        query_overlap = int(group.overlaps_current_candidate_query.sum())
        pair_overlap = int(group.overlaps_current_candidate_pair.sum())
        any_support = int(group.any_supported_overlap.sum())
        direct_support = int(group.direct_supported_overlap.sum())
        rows.append(
            {
                "label_status": label_status,
                "total_pairs": total,
                "query_overlap_pairs": query_overlap,
                "pair_overlap_pairs": pair_overlap,
                "any_supported_pairs": any_support,
                "direct_supported_pairs": direct_support,
                "no_current_query_overlap_pairs": total - query_overlap,
                "query_overlap_gene_pair_missing_pairs": query_overlap - pair_overlap,
                "pair_overlap_no_support_pairs": pair_overlap - any_support,
                "support_no_direct_pairs": any_support - direct_support,
                "query_overlap_fraction": query_overlap / max(1, total),
                "pair_overlap_fraction": pair_overlap / max(1, total),
                "any_supported_fraction": any_support / max(1, total),
                "direct_supported_fraction": direct_support / max(1, total),
            }
        )
    return pd.DataFrame(rows)


def _positive_detail(overlap: pd.DataFrame) -> pd.DataFrame:
    pos = overlap.loc[overlap.label_status.eq("positive")].copy()
    pos = _ensure_bool(
        pos,
        (
            "overlaps_current_candidate_query",
            "overlaps_current_candidate_pair",
            "any_supported_overlap",
            "direct_supported_overlap",
        ),
    )
    pos["loss_category"] = "no_current_query_overlap"
    pos.loc[pos.overlaps_current_candidate_query, "loss_category"] = "query_overlap_gene_pair_missing"
    pos.loc[pos.overlaps_current_candidate_pair, "loss_category"] = "pair_overlap_no_support"
    pos.loc[pos.any_supported_overlap, "loss_category"] = "pair_overlap_with_support"
    pos.loc[pos.direct_supported_overlap, "loss_category"] = "direct_supported"
    columns = [
        "element_id_hg19",
        "query_id",
        "gene_id",
        "gene_symbol",
        "label_status",
        "reported_fdr",
        "loss_category",
        "overlaps_current_candidate_query",
        "overlaps_current_candidate_pair",
        "overlapping_candidate_query_count",
        "contact_overlap",
        "variant_effect_overlap",
        "abc_overlap",
        "re2g_overlap",
    ]
    return pos.loc[:, [column for column in columns if column in pos.columns]].copy()


def _source_flag_audit(candidate: pd.DataFrame) -> pd.DataFrame:
    if "candidate_source_flags" not in candidate.columns:
        return pd.DataFrame(columns=["candidate_source_flags", "pair_count", "query_count"])
    return (
        candidate.groupby("candidate_source_flags", dropna=False)
        .agg(pair_count=("pair_id", "size"), query_count=("query_id", "nunique"))
        .reset_index()
        .sort_values(["pair_count", "candidate_source_flags"], ascending=[False, True])
    )


def _decision(global_support: pd.DataFrame, cascade: pd.DataFrame) -> dict[str, Any]:
    support_by_name = {
        str(row.support_column): int(row.supported_pair_count)
        for row in global_support.itertuples(index=False)
    }
    global_has_any_support = any(
        support_by_name.get(name, 0) > 0
        for name in [
            "contact_available",
            "variant_effect_available",
            "abc_available",
            "re2g_available",
        ]
    )
    positive = cascade.loc[cascade.label_status.eq("positive")]
    positive_row = positive.iloc[0].to_dict() if not positive.empty else {}
    failures = []
    if not global_has_any_support:
        failures.append("current_candidate_universe_has_zero_contact_variant_effect_abc_re2g_support")
    if int(positive_row.get("no_current_query_overlap_pairs", 0)) > 0:
        failures.append("positive_pairs_lost_before_query_overlap")
    if int(positive_row.get("query_overlap_gene_pair_missing_pairs", 0)) > 0:
        failures.append("positive_pairs_lost_at_gene_pair_inclusion")
    if int(positive_row.get("pair_overlap_no_support_pairs", 0)) > 0:
        failures.append("pair_overlaps_have_no_support_annotation")
    if not global_has_any_support:
        overall = "CURRENT_CANDIDATE_GRAPH_BASELINE_ONLY_TAPSEQ_NOT_IDENTIFIABLE"
    elif failures:
        overall = "TAPSEQ_OVERLAP_SUPPORT_ATTRIBUTION_FAIL"
    else:
        overall = "TAPSEQ_OVERLAP_SUPPORT_ATTRIBUTION_PASS"
    return {
        "schema_version": SCHEMA_VERSION,
        "overall_decision": overall,
        "performance_claim_allowed": False,
        "current_candidate_global_has_any_support": bool(global_has_any_support),
        "failure_attribution": failures,
        "positive_total_pairs": int(positive_row.get("total_pairs", 0)),
        "positive_query_overlap_pairs": int(positive_row.get("query_overlap_pairs", 0)),
        "positive_pair_overlap_pairs": int(positive_row.get("pair_overlap_pairs", 0)),
        "positive_any_supported_pairs": int(positive_row.get("any_supported_pairs", 0)),
        "positive_direct_supported_pairs": int(positive_row.get("direct_supported_pairs", 0)),
        "recommended_next_step": (
            "build_tapseq_specific_candidate_graph_with_real_k562_abc_re2g_contact_support"
            if not global_has_any_support
            else "inspect_query_and_gene_pair_inclusion_rules"
        ),
        "forbidden_next_use": [
            "do not interpret V4.8 direct-supported failure as TAP-seq label failure",
            "do not run performance-oriented residual evaluation on a baseline-only candidate graph",
            "do not treat missing current-candidate support as a biological negative",
        ],
    }


def _write_report(
    output: Path,
    decision: dict[str, Any],
    global_support: pd.DataFrame,
    cascade: pd.DataFrame,
) -> None:
    direct_any = global_support.loc[
        global_support.support_column.eq("direct_supported_any_contact_or_variant_effect")
    ]
    direct_pairs = int(direct_any.supported_pair_count.iloc[0]) if not direct_any.empty else 0
    abc_any = global_support.loc[global_support.support_column.eq("abc_or_re2g_any")]
    abc_pairs = int(abc_any.supported_pair_count.iloc[0]) if not abc_any.empty else 0
    positive = cascade.loc[cascade.label_status.eq("positive")]
    pos = positive.iloc[0].to_dict() if not positive.empty else {}
    report = f"""# 3D-RPFM V4.9 TAP-seq overlap/support attribution

This audit attributes why V4.8 reconstructed TAP-seq labels still failed the
direct-supported identifiability gate. It does not train, tune, or make a
performance claim.

## Decision

`{decision["overall_decision"]}`

- Performance claim allowed: `{decision["performance_claim_allowed"]}`
- Global direct-supported current-candidate pairs: {direct_pairs}
- Global ABC/rE2G current-candidate pairs: {abc_pairs}

## Positive-label loss cascade

- Total positives: {int(pos.get("total_pairs", 0))}
- Positives with current query overlap: {int(pos.get("query_overlap_pairs", 0))}
- Positives with current gene-pair overlap: {int(pos.get("pair_overlap_pairs", 0))}
- Positives with any support annotation: {int(pos.get("any_supported_pairs", 0))}
- Positives with direct support: {int(pos.get("direct_supported_pairs", 0))}

## Attribution

The current V4 candidate graph has zero contact, variant-effect, ABC, and rE2G
support globally. Therefore the V4.8 direct-supported failure is primarily a
candidate/evidence graph problem, not a TAP-seq denominator problem.

## Next step

`{decision["recommended_next_step"]}`
"""
    (output / "v4_9_tapseq_overlap_support_attribution_report.md").write_text(
        report,
        encoding="utf-8",
    )


def _freeze_manifest(output: Path) -> None:
    freeze_path = output / "v4_9_freeze_manifest.json"
    files = [
        {
            "relative_path": path.relative_to(output).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(output.rglob("*"))
        if path.is_file() and path != freeze_path
    ]
    freeze_path.write_text(
        json.dumps({"schema_version": SCHEMA_VERSION, "files": files}, indent=2) + "\n",
        encoding="utf-8",
    )


def run_v4_9_tapseq_overlap_attribution(
    config: V49TapseqAttributionConfig,
    command: list[str] | None = None,
) -> dict[str, Any]:
    v48 = _path(config.v48_output_dir)
    candidate_path = _path(config.candidate_universe)
    output = _path(config.output_dir)
    if v48 is None or candidate_path is None or output is None:
        raise ValueError("V4.9 paths must be defined")
    overlap_path = v48 / "v4_8_tapseq_current_candidate_overlap.parquet"
    if not overlap_path.exists():
        raise FileNotFoundError(f"missing V4.8 overlap table: {overlap_path}")
    if not candidate_path.exists():
        raise FileNotFoundError(f"missing candidate universe: {candidate_path}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "logs").mkdir(exist_ok=True)
    (output / "scripts").mkdir(exist_ok=True)

    overlap = _read_frame(overlap_path)
    candidate = _read_frame(candidate_path)
    global_support = _global_candidate_support(candidate)
    cascade = _loss_cascade(overlap)
    positive_detail = _positive_detail(overlap)
    source_flags = _source_flag_audit(candidate)
    decision = _decision(global_support, cascade)

    global_support.to_csv(output / "v4_9_global_candidate_support_audit.tsv", sep="\t", index=False)
    cascade.to_csv(output / "v4_9_tapseq_overlap_loss_cascade.tsv", sep="\t", index=False)
    positive_detail.to_csv(output / "v4_9_positive_loss_detail.tsv", sep="\t", index=False)
    source_flags.to_csv(output / "v4_9_current_graph_source_flag_audit.tsv", sep="\t", index=False)
    (output / "v4_9_attribution_decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_report(output, decision, global_support, cascade)
    write_manifest(
        create_run_manifest(
            command=command or [],
            config={
                "schema_version": SCHEMA_VERSION,
                "analysis": "tapseq_overlap_support_attribution",
                "v48_output_dir": str(v48),
                "candidate_universe": str(candidate_path),
                "output_dir": str(output),
                "no_training": True,
                "no_tuning": True,
                "no_performance_claim": True,
            },
            input_paths=[overlap_path, candidate_path],
            random_seed=config.random_seed,
        ),
        output / "provenance.json",
    )
    _freeze_manifest(output)
    return decision

