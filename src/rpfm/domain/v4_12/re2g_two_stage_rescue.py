from __future__ import annotations

import gzip
import json
import math
import shutil
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rpfm.runtime import create_run_manifest, sha256_file, write_manifest


SCHEMA_VERSION = "4.12.0"
DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_12_re2g_two_stage_tapseq_rescue_20260630"
)
DEFAULT_V48_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_8_tapseq_denominator_reconstruction_20260630"
)
DEFAULT_V410_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_10_tapseq_specific_candidate_graph_20260630"
)
DEFAULT_V411_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v4_11_re2g_contact_file_rescue_dryrun_20260630"
)
DEFAULT_DOWNLOAD_DIR = Path("/mnt/d/3D_RPFM/storage/raw/regulatory/encode_re2g_k562_v4_12")


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        if not np.isfinite(value):
            return None
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except ValueError:
            return str(value)
    return value


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(value), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _bytes_to_mb(value: int | float | None) -> float:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return math.nan
    return float(value) / (1024**2)


@dataclass(frozen=True)
class V412Re2GTwoStageRescueConfig:
    output_dir: Path = DEFAULT_OUTPUT_DIR
    v48_output_dir: Path = DEFAULT_V48_DIR
    v410_output_dir: Path = DEFAULT_V410_DIR
    v411_output_dir: Path = DEFAULT_V411_DIR
    download_dir: Path = DEFAULT_DOWNLOAD_DIR
    user_agent: str = "3D-RPFM-V4.12-two-stage-re2g-rescue/1.0"
    random_seed: int = 20260630
    chunk_size: int = 250_000
    min_direct_supported_positive_pairs: int = 50
    min_direct_supported_nonhit_pairs: int = 200
    min_distal_direct_supported_positives: int = 20
    min_direct_supported_query_fraction: float = 0.05
    min_multigene_direct_supported_queries: int = 20


def _read_tapseq_labels(v48_dir: Path) -> pd.DataFrame:
    path = v48_dir / "v4_8_tapseq_label_registry.parquet"
    labels = pd.read_parquet(path)
    required = {
        "query_id",
        "pair_id",
        "chrom_grch38",
        "start_grch38",
        "end_grch38",
        "gene_id",
        "gene_symbol",
        "label_status",
        "candidate_gene_count",
    }
    missing = required.difference(labels.columns)
    if missing:
        raise ValueError(f"TAP-seq registry missing columns: {sorted(missing)}")
    out = labels.copy()
    out["chrom_grch38"] = out["chrom_grch38"].astype(str)
    out["start_grch38"] = pd.to_numeric(out["start_grch38"], errors="raise").astype(int)
    out["end_grch38"] = pd.to_numeric(out["end_grch38"], errors="raise").astype(int)
    out["gene_id"] = out["gene_id"].astype(str).str.split(".").str[0]
    return out


def _read_v410_graph(v410_dir: Path) -> pd.DataFrame:
    path = v410_dir / "v4_10_tapseq_candidate_graph.parquet"
    graph = pd.read_parquet(path)
    graph["gene_id"] = graph["gene_id"].astype(str).str.split(".").str[0]
    for column in ["contact_available", "direct_supported_candidate"]:
        if column not in graph.columns:
            graph[column] = False
        graph[column] = graph[column].fillna(False).astype(bool)
    if "nasser_abs_distance_min" not in graph.columns:
        graph["nasser_abs_distance_min"] = np.nan
    return graph


def _read_v411_selection(v411_dir: Path) -> pd.DataFrame:
    path = v411_dir / "v4_11_exact_file_selection.tsv"
    selection = pd.read_csv(path, sep="\t")
    required = {"file_accession", "selection_tier", "download_url", "file_size_bytes", "output_type"}
    missing = required.difference(selection.columns)
    if missing:
        raise ValueError(f"V4.11 selection missing columns: {sorted(missing)}")
    return selection


def _download_file(url: str, output_path: Path, user_agent: str) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    status = "downloaded"
    if output_path.exists() and output_path.stat().st_size > 0:
        status = "already_present"
    else:
        request = urllib.request.Request(url, headers={"User-Agent": user_agent})
        tmp = output_path.with_suffix(output_path.suffix + ".tmp")
        with urllib.request.urlopen(request, timeout=300) as response, tmp.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        tmp.replace(output_path)
    return {
        "download_url": url,
        "local_path": str(output_path),
        "status": status,
        "bytes": output_path.stat().st_size,
        "sha256": sha256_file(output_path),
    }


def download_selected_files(
    selection: pd.DataFrame,
    *,
    tier: str,
    config: V412Re2GTwoStageRescueConfig,
) -> pd.DataFrame:
    selected = selection.loc[
        selection.selection_tier.eq(tier)
        & selection.download_action.isin(["download_if_user_approves", "optional_download_after_primary_overlap"])
    ].copy()
    rows: list[dict[str, Any]] = []
    for row in selected.itertuples(index=False):
        url = str(row.download_url)
        suffix = Path(url.split("?")[0]).name
        local_path = config.download_dir / str(row.file_accession) / suffix
        result = _download_file(url, local_path, config.user_agent)
        rows.append(
            {
                "stage": tier,
                "file_accession": row.file_accession,
                "output_type": row.output_type,
                "selection_tier": row.selection_tier,
                "expected_bytes": int(float(row.file_size_bytes)),
                **result,
            }
        )
    return pd.DataFrame(rows)


def _read_bed_header(path: Path) -> list[str]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", errors="replace") as handle:
        for line in handle:
            if line.startswith("#"):
                return line.removeprefix("#").rstrip("\n").split("\t")
            if line.strip():
                return line.rstrip("\n").split("\t")
    raise ValueError(f"empty rE2G BED file: {path}")


def _standard_gene_column(columns: list[str]) -> str:
    for candidate in ["TargetGeneEnsemblID", "TargetGeneEnsembl_ID", "target_gene_ensembl_id"]:
        if candidate in columns:
            return candidate
    raise ValueError("rE2G BED missing target Ensembl gene column")


def _match_evidence_chunk(
    chunk: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    file_accession: str,
    support_mode: str,
) -> pd.DataFrame:
    if chunk.empty:
        return pd.DataFrame()
    columns = list(chunk.columns)
    gene_column = _standard_gene_column(columns)
    score_column = "Score" if "Score" in columns else None
    abc_column = "ABC.Score" if "ABC.Score" in columns else ("ABC.Score.Feature" if "ABC.Score.Feature" in columns else None)
    contact_column = (
        "hic_contact"
        if "hic_contact" in columns
        else ("3DContact.Feature" if "3DContact.Feature" in columns else None)
    )
    needed = chunk.loc[
        chunk["#chr" if "#chr" in chunk.columns else "chr"].astype(str).isin(set(labels.chrom_grch38))
    ].copy()
    chrom_col = "#chr" if "#chr" in needed.columns else "chr"
    if needed.empty:
        return pd.DataFrame()
    needed["gene_id"] = needed[gene_column].astype(str).str.split(".").str[0]
    needed = needed.loc[needed.gene_id.isin(set(labels.gene_id))].copy()
    if needed.empty:
        return pd.DataFrame()
    needed["start"] = pd.to_numeric(needed["start"], errors="coerce")
    needed["end"] = pd.to_numeric(needed["end"], errors="coerce")
    needed = needed.dropna(subset=["start", "end"]).copy()
    needed["start"] = needed["start"].astype(int)
    needed["end"] = needed["end"].astype(int)
    label_groups = {
        (chrom, gene): group
        for (chrom, gene), group in labels.groupby(["chrom_grch38", "gene_id"], sort=False)
    }
    rows: list[dict[str, Any]] = []
    for ev_dict in needed.to_dict(orient="records"):
        group = label_groups.get((str(ev_dict[chrom_col]), str(ev_dict["gene_id"])))
        if group is None or group.empty:
            continue
        overlaps = group.loc[
            group.start_grch38.lt(int(ev_dict["end"])) & group.end_grch38.gt(int(ev_dict["start"]))
        ]
        if overlaps.empty:
            continue
        score = float(ev_dict.get(score_column, np.nan)) if score_column else math.nan
        abc = float(ev_dict.get(abc_column, np.nan)) if abc_column else math.nan
        contact = float(ev_dict.get(contact_column, np.nan)) if contact_column else math.nan
        for label in overlaps.itertuples(index=False):
            rows.append(
                {
                    "query_id": label.query_id,
                    "pair_id": label.pair_id,
                    "gene_id": label.gene_id,
                    "gene_symbol": label.gene_symbol,
                    "label_status": label.label_status,
                    "candidate_gene_count": int(label.candidate_gene_count),
                    "file_accession": file_accession,
                    "support_mode": support_mode,
                    "element_chrom": ev_dict[chrom_col],
                    "element_start": int(ev_dict["start"]),
                    "element_end": int(ev_dict["end"]),
                    "re2g_score": score,
                    "abc_score": abc,
                    "contact_score": contact,
                    "distance_to_tss": float(
                        ev_dict.get("distance", ev_dict.get("distanceToTSS.Feature", np.nan))
                    ),
                }
            )
    return pd.DataFrame(rows)


def parse_re2g_matches(
    download_manifest: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    support_mode: str,
    config: V412Re2GTwoStageRescueConfig,
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    usecols_base = {"chr", "#chr", "start", "end", "TargetGeneEnsemblID", "TargetGeneEnsembl_ID", "Score"}
    optional_cols = {
        "ABC.Score",
        "ABC.Score.Feature",
        "hic_contact",
        "3DContact.Feature",
        "distance",
        "distanceToTSS.Feature",
        "TargetGene",
        "CellType",
    }
    for item in download_manifest.itertuples(index=False):
        path = Path(str(item.local_path))
        header = _read_bed_header(path)
        usecols = [column for column in header if column in usecols_base | optional_cols]
        if "#chr" in header and "#chr" not in usecols:
            usecols.append("#chr")
        if "chr" in header and "chr" not in usecols:
            usecols.append("chr")
        for chunk in pd.read_csv(
            path,
            sep="\t",
            comment="#",
            names=header,
            header=None,
            compression="gzip" if path.suffix == ".gz" else None,
            usecols=usecols,
            chunksize=config.chunk_size,
            low_memory=False,
        ):
            matched = _match_evidence_chunk(
                chunk,
                labels,
                file_accession=str(item.file_accession),
                support_mode=support_mode,
            )
            if not matched.empty:
                rows.append(matched)
    if not rows:
        return pd.DataFrame(
            columns=[
                "query_id",
                "pair_id",
                "gene_id",
                "gene_symbol",
                "label_status",
                "candidate_gene_count",
                "file_accession",
                "support_mode",
                "element_chrom",
                "element_start",
                "element_end",
                "re2g_score",
                "abc_score",
                "contact_score",
                "distance_to_tss",
            ]
        )
    return pd.concat(rows, ignore_index=True).drop_duplicates()


def summarize_support(
    graph: pd.DataFrame,
    matches: pd.DataFrame,
    *,
    support_column: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    values = graph.copy()
    if matches.empty:
        values[support_column] = False
    else:
        supported_pairs = set(matches.pair_id.astype(str))
        values[support_column] = values.pair_id.astype(str).isin(supported_pairs)
    values["combined_direct_with_re2g"] = values.direct_supported_candidate | values[support_column]
    values["distal_combined"] = (
        values["combined_direct_with_re2g"]
        & pd.to_numeric(values["nasser_abs_distance_min"], errors="coerce").ge(10_000).fillna(False)
    )
    pos = values.label_status.eq("positive")
    nonhit = values.label_status.eq("assayed_nonhit")
    combined = values.combined_direct_with_re2g
    direct_query_fraction = values.loc[combined, "query_id"].nunique() / max(1, values.query_id.nunique())
    gate_pass = (
        int((pos & combined).sum()) >= 50
        and int((nonhit & combined).sum()) >= 200
        and int((pos & values.distal_combined).sum()) >= 20
        and direct_query_fraction >= 0.05
        and int(values.loc[combined & pd.to_numeric(values.candidate_gene_count, errors="coerce").gt(1), "query_id"].nunique())
        >= 20
    )
    summary = {
        "support_column": support_column,
        "support_pair_count": int(values[support_column].sum()),
        "support_positive_pair_count": int((pos & values[support_column]).sum()),
        "support_nonhit_pair_count": int((nonhit & values[support_column]).sum()),
        "combined_direct_positive_pair_count": int((pos & combined).sum()),
        "combined_direct_nonhit_pair_count": int((nonhit & combined).sum()),
        "combined_direct_query_count": int(values.loc[combined, "query_id"].nunique()),
        "combined_direct_query_fraction": float(direct_query_fraction),
        "combined_distal_positive_pair_count": int((pos & values.distal_combined).sum()),
        "combined_multigene_direct_query_count": int(
            values.loc[combined & pd.to_numeric(values.candidate_gene_count, errors="coerce").gt(1), "query_id"].nunique()
        ),
        "gate_pass": bool(gate_pass),
    }
    return values, summary


def _aggregate_matches(matches: pd.DataFrame) -> pd.DataFrame:
    if matches.empty:
        return matches
    return (
        matches.groupby(["pair_id", "query_id", "gene_id", "gene_symbol", "label_status", "support_mode"], dropna=False)
        .agg(
            file_accessions=("file_accession", lambda values: ";".join(sorted(set(map(str, values))))),
            match_count=("file_accession", "size"),
            max_re2g_score=("re2g_score", "max"),
            max_abc_score=("abc_score", "max"),
            max_contact_score=("contact_score", "max"),
            min_abs_distance_to_tss=("distance_to_tss", lambda values: float(np.nanmin(np.abs(values)))),
        )
        .reset_index()
    )


def build_decision(
    primary_summary: dict[str, Any],
    full_summary: dict[str, Any] | None,
    *,
    full_downloaded: bool,
) -> dict[str, Any]:
    if primary_summary["gate_pass"]:
        decision = "PRIMARY_RE2G_RESCUE_GATE_PASS"
    elif full_summary and full_summary["gate_pass"]:
        decision = "PRIMARY_FAIL_FULL_SCORE_SENSITIVITY_GATE_PASS"
    elif full_downloaded:
        decision = "PRIMARY_AND_FULL_SCORE_RESCUE_GATE_FAIL"
    else:
        decision = "PRIMARY_RE2G_RESCUE_GATE_FAIL_FULL_NOT_RUN"
    return {
        "schema_version": SCHEMA_VERSION,
        "overall_decision": decision,
        "performance_claim_allowed": False,
        "training_allowed": False,
        "primary_gate_pass": bool(primary_summary["gate_pass"]),
        "full_score_sensitivity_gate_pass": bool(full_summary["gate_pass"]) if full_summary else False,
        "full_score_downloaded": bool(full_downloaded),
        "primary_summary": primary_summary,
        "full_score_summary": full_summary or {},
        "claim_boundary": [
            "Thresholded rE2G files define primary direct support.",
            "Full-score rE2G files are sensitivity/exploratory unless a cutoff is pre-registered later.",
            "This run downloads and audits evidence overlap only; it does not train or tune a model.",
        ],
    }


def _write_report(output: Path, decision: dict[str, Any], download_manifest: pd.DataFrame) -> None:
    report = f"""# V4.12 two-stage rE2G TAP-seq rescue

Schema version: `{SCHEMA_VERSION}`

## Decision

`{decision["overall_decision"]}`

## Primary thresholded rE2G summary

```json
{json.dumps(_json_safe(decision["primary_summary"]), indent=2, sort_keys=True)}
```

## Full-score sensitivity summary

```json
{json.dumps(_json_safe(decision["full_score_summary"]), indent=2, sort_keys=True)}
```

## Download manifest

```text
{download_manifest.to_string(index=False) if len(download_manifest) else "No files downloaded."}
```

## Boundary

- Primary support uses only thresholded ENCODE-rE2G element-gene links.
- Full-score BED support is reported separately as sensitivity/exploratory support.
- No model training, tuning, threshold selection, or performance claim is made in V4.12.
"""
    (output / "v4_12_re2g_two_stage_rescue_report.md").write_text(report, encoding="utf-8")


def _freeze_manifest(output: Path) -> None:
    freeze_path = output / "v4_12_freeze_manifest.json"
    files = [
        {
            "relative_path": path.relative_to(output).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(output.rglob("*"))
        if path.is_file() and path != freeze_path
    ]
    _write_json(freeze_path, {"schema_version": SCHEMA_VERSION, "files": files})


def run_v4_12_re2g_two_stage_rescue(
    config: V412Re2GTwoStageRescueConfig,
    command: list[str] | None = None,
) -> dict[str, Any]:
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    labels = _read_tapseq_labels(config.v48_output_dir)
    graph = _read_v410_graph(config.v410_output_dir)
    selection = _read_v411_selection(config.v411_output_dir)

    primary_downloads = download_selected_files(selection, tier="primary", config=config)
    primary_matches = parse_re2g_matches(primary_downloads, labels, support_mode="primary_thresholded", config=config)
    primary_graph, primary_summary = summarize_support(
        graph,
        primary_matches,
        support_column="primary_re2g_available",
    )

    full_downloads = pd.DataFrame()
    full_matches = pd.DataFrame()
    full_summary: dict[str, Any] | None = None
    full_graph = primary_graph
    if not primary_summary["gate_pass"]:
        full_downloads = download_selected_files(selection, tier="optional_full_score", config=config)
        full_matches = parse_re2g_matches(full_downloads, labels, support_mode="full_score_sensitivity", config=config)
        full_graph, full_summary = summarize_support(
            graph,
            full_matches,
            support_column="full_score_re2g_available",
        )

    download_manifest = pd.concat([primary_downloads, full_downloads], ignore_index=True)
    primary_agg = _aggregate_matches(primary_matches)
    full_agg = _aggregate_matches(full_matches)
    decision = build_decision(
        primary_summary,
        full_summary,
        full_downloaded=not full_downloads.empty,
    )

    download_manifest.to_csv(output / "v4_12_download_manifest.tsv", sep="\t", index=False)
    primary_matches.to_parquet(output / "v4_12_primary_re2g_pair_matches.parquet", index=False)
    primary_agg.to_csv(output / "v4_12_primary_re2g_pair_support.tsv", sep="\t", index=False)
    primary_graph.to_parquet(output / "v4_12_primary_augmented_candidate_graph.parquet", index=False)
    if not full_matches.empty:
        full_matches.to_parquet(output / "v4_12_full_score_re2g_pair_matches.parquet", index=False)
        full_agg.to_csv(output / "v4_12_full_score_re2g_pair_support.tsv", sep="\t", index=False)
        full_graph.to_parquet(output / "v4_12_full_score_augmented_candidate_graph.parquet", index=False)
    else:
        pd.DataFrame().to_parquet(output / "v4_12_full_score_re2g_pair_matches.parquet", index=False)
        pd.DataFrame().to_csv(output / "v4_12_full_score_re2g_pair_support.tsv", sep="\t", index=False)
    _write_json(output / "v4_12_re2g_two_stage_gate.json", decision)
    _write_report(output, decision, download_manifest)
    write_manifest(
        create_run_manifest(
            command=command or sys.argv,
            config={
                "schema_version": SCHEMA_VERSION,
                "analysis": "v4_12_re2g_two_stage_tapseq_rescue",
                "primary_then_full_if_needed": True,
            },
            input_paths=[
                config.v48_output_dir / "v4_8_tapseq_label_registry.parquet",
                config.v410_output_dir / "v4_10_tapseq_candidate_graph.parquet",
                config.v411_output_dir / "v4_11_exact_file_selection.tsv",
                *[Path(str(path)) for path in download_manifest.local_path.tolist()],
            ],
            random_seed=config.random_seed,
        ),
        output / "provenance.json",
    )
    script_dir = output / "scripts"
    script_dir.mkdir(exist_ok=True)
    source_script = Path(__file__).resolve().parents[4] / "workflow" / "scripts"
    if source_script.exists():
        for script in sorted(source_script.glob("run_v4_12_*.py")):
            shutil.copy2(script, script_dir / script.name)
    _freeze_manifest(output)
    return decision
