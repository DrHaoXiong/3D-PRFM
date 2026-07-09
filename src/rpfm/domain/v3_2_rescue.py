from __future__ import annotations

import gzip
import json
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rpfm.domain.v3_1 import _json_safe, _pearson, _sigmoid, now_utc
from rpfm.domain.v3_2 import (
    _distance_bin_matched_delta,
    _fit_logistic_delta,
    _normalize_candidate_frame,
)
from rpfm.runtime import create_run_manifest, sha256_file, write_manifest


DEFAULT_OUTPUT_DIR = Path(
    "/mnt/d/3D_RPFM/storage/processed/v3_2_evidence_label_rescue_20260628"
)
DEFAULT_V3_1_ROOT = Path(
    "/mnt/d/3D_RPFM/storage/processed/v3_1_residual_decontamination_20260628"
)
DEFAULT_STORAGE_ROOT = Path("/mnt/d/3D_RPFM/storage")
SCHEMA_VERSION = "3.2b.0"


@dataclass(frozen=True)
class ContactResource:
    resource_id: str
    experiment: str
    assay: str
    target: str
    context_id: str
    assembly: str
    file_type: str
    url: str
    expected_bytes: int
    auto_download: bool
    attach_policy: str
    notes: str


@dataclass(frozen=True)
class V32EvidenceRescueConfig:
    output_dir: Path = DEFAULT_OUTPUT_DIR
    v3_1_root: Path = DEFAULT_V3_1_ROOT
    storage_root: Path = DEFAULT_STORAGE_ROOT
    promoter_window_bp: int = 2_000
    max_auto_download_bytes: int = 10_000_000
    seed: int = 20260628


RESOURCES = (
    ContactResource(
        resource_id="ENCFF256ZMD",
        experiment="ENCSR479XDG",
        assay="intact Hi-C",
        target="untargeted",
        context_id="K562",
        assembly="GRCh38",
        file_type="bedpe loops",
        url="https://www.encodeproject.org/files/ENCFF256ZMD/@@download/ENCFF256ZMD.bedpe.gz",
        expected_bytes=2_869_470,
        auto_download=True,
        attach_policy="element_anchor_to_gene_promoter_anchor",
        notes="ENCODE K562 intact Hi-C loop calls; small processed loop file.",
    ),
    ContactResource(
        resource_id="ENCFF598CLH",
        experiment="ENCSR479XDG",
        assay="intact Hi-C",
        target="untargeted",
        context_id="K562",
        assembly="GRCh38",
        file_type="bedpe loops",
        url="https://www.encodeproject.org/files/ENCFF598CLH/@@download/ENCFF598CLH.bedpe.gz",
        expected_bytes=2_960_986,
        auto_download=True,
        attach_policy="element_anchor_to_gene_promoter_anchor",
        notes="ENCODE K562 intact Hi-C replicate/processed loop calls; small processed loop file.",
    ),
    ContactResource(
        resource_id="ENCFF657QKE",
        experiment="ENCSR545YBD",
        assay="in situ Hi-C",
        target="untargeted",
        context_id="K562",
        assembly="GRCh38",
        file_type="bedpe loops",
        url="https://www.encodeproject.org/files/ENCFF657QKE/@@download/ENCFF657QKE.bedpe.gz",
        expected_bytes=208_215,
        auto_download=True,
        attach_policy="element_anchor_to_gene_promoter_anchor",
        notes="ENCODE K562 in situ Hi-C loop calls; small processed loop file.",
    ),
    ContactResource(
        resource_id="ENCFF134HIZ",
        experiment="ENCSR545YBD",
        assay="in situ Hi-C",
        target="untargeted",
        context_id="K562",
        assembly="GRCh38",
        file_type="bedpe loops",
        url="https://www.encodeproject.org/files/ENCFF134HIZ/@@download/ENCFF134HIZ.bedpe.gz",
        expected_bytes=584_314,
        auto_download=True,
        attach_policy="element_anchor_to_gene_promoter_anchor",
        notes="ENCODE K562 in situ Hi-C loop calls; small processed loop file.",
    ),
    ContactResource(
        resource_id="ENCFF440HUR",
        experiment="ENCSR545YBD",
        assay="in situ Hi-C",
        target="untargeted",
        context_id="K562",
        assembly="GRCh38",
        file_type="bedpe loops",
        url="https://www.encodeproject.org/files/ENCFF440HUR/@@download/ENCFF440HUR.bedpe.gz",
        expected_bytes=638_419,
        auto_download=True,
        attach_policy="element_anchor_to_gene_promoter_anchor",
        notes="ENCODE K562 in situ Hi-C loop calls; small processed loop file.",
    ),
    ContactResource(
        resource_id="ENCFF693XIL",
        experiment="ENCSR545YBD",
        assay="in situ Hi-C",
        target="untargeted",
        context_id="K562",
        assembly="GRCh38",
        file_type="bedpe loops",
        url="https://www.encodeproject.org/files/ENCFF693XIL/@@download/ENCFF693XIL.bedpe.gz",
        expected_bytes=900_362,
        auto_download=True,
        attach_policy="element_anchor_to_gene_promoter_anchor",
        notes="ENCODE K562 in situ Hi-C loop calls; small processed loop file.",
    ),
    ContactResource(
        resource_id="ENCFF757IIX",
        experiment="ENCSR545YBD",
        assay="in situ Hi-C",
        target="untargeted",
        context_id="K562",
        assembly="GRCh38",
        file_type="bedpe loops",
        url="https://www.encodeproject.org/files/ENCFF757IIX/@@download/ENCFF757IIX.bedpe.gz",
        expected_bytes=1_290_782,
        auto_download=True,
        attach_policy="element_anchor_to_gene_promoter_anchor",
        notes="ENCODE K562 in situ Hi-C loop calls; small processed loop file.",
    ),
    ContactResource(
        resource_id="ENCFF845GJG",
        experiment="ENCSR545YBD",
        assay="in situ Hi-C",
        target="untargeted",
        context_id="K562",
        assembly="GRCh38",
        file_type="bedpe loops",
        url="https://www.encodeproject.org/files/ENCFF845GJG/@@download/ENCFF845GJG.bedpe.gz",
        expected_bytes=74_048,
        auto_download=True,
        attach_policy="element_anchor_to_gene_promoter_anchor",
        notes="ENCODE K562 in situ Hi-C loop calls; small processed loop file.",
    ),
    ContactResource(
        resource_id="ENCFF759YBZ",
        experiment="ENCSR880DSH",
        assay="ChIA-PET",
        target="RNAPII",
        context_id="K562",
        assembly="GRCh38",
        file_type="bedpe loops",
        url="https://www.encodeproject.org/files/ENCFF759YBZ/@@download/ENCFF759YBZ.bedpe.gz",
        expected_bytes=1_944_869,
        auto_download=True,
        attach_policy="element_anchor_to_gene_promoter_anchor",
        notes="ENCODE K562 RNAPII ChIA-PET loops; task-matched promoter-linked contact evidence.",
    ),
    ContactResource(
        resource_id="ENCFF030PMM",
        experiment="ENCSR880DSH",
        assay="ChIA-PET",
        target="RNAPII",
        context_id="K562",
        assembly="GRCh38",
        file_type="bedpe loops",
        url="https://www.encodeproject.org/files/ENCFF030PMM/@@download/ENCFF030PMM.bedpe.gz",
        expected_bytes=3_075_373,
        auto_download=True,
        attach_policy="element_anchor_to_gene_promoter_anchor",
        notes="ENCODE K562 RNAPII ChIA-PET loops; task-matched promoter-linked contact evidence.",
    ),
    ContactResource(
        resource_id="ENCFF511QFN",
        experiment="ENCSR880DSH",
        assay="ChIA-PET",
        target="RNAPII",
        context_id="K562",
        assembly="GRCh38",
        file_type="bedpe loops",
        url="https://www.encodeproject.org/files/ENCFF511QFN/@@download/ENCFF511QFN.bedpe.gz",
        expected_bytes=11_964_739,
        auto_download=True,
        attach_policy="manual_size_over_auto_limit_task_matched",
        notes="ENCODE K562 RNAPII ChIA-PET loops; relevant but exceeds default 10 MB auto-download cap.",
    ),
    ContactResource(
        resource_id="ENCFF607PZX",
        experiment="ENCSR597AKG",
        assay="ChIA-PET",
        target="CTCF",
        context_id="K562",
        assembly="GRCh38",
        file_type="bedpe loops",
        url="https://www.encodeproject.org/files/ENCFF607PZX/@@download/ENCFF607PZX.bedpe.gz",
        expected_bytes=1_736_295,
        auto_download=True,
        attach_policy="architectural_sensitivity_only",
        notes="ENCODE K562 CTCF ChIA-PET loops; architectural, not enhancer-promoter primary.",
    ),
    ContactResource(
        resource_id="ENCFF118PBQ",
        experiment="ENCSR597AKG",
        assay="ChIA-PET",
        target="CTCF",
        context_id="K562",
        assembly="GRCh38",
        file_type="bedpe loops",
        url="https://www.encodeproject.org/files/ENCFF118PBQ/@@download/ENCFF118PBQ.bedpe.gz",
        expected_bytes=2_240_936,
        auto_download=True,
        attach_policy="architectural_sensitivity_only",
        notes="ENCODE K562 CTCF ChIA-PET loops; architectural, not enhancer-promoter primary.",
    ),
    ContactResource(
        resource_id="ENCFF002EMS",
        experiment="ENCSR000FDG",
        assay="ChIA-PET",
        target="H3K27ac",
        context_id="K562",
        assembly="hg19",
        file_type="tsv loops",
        url="https://www.encodeproject.org/files/ENCFF002EMS/@@download/ENCFF002EMS.tsv",
        expected_bytes=52_013,
        auto_download=True,
        attach_policy="download_only_liftover_required_before_attach",
        notes="K562 H3K27ac ChIA-PET loops are highly relevant but hg19; not attached without liftover.",
    ),
    ContactResource(
        resource_id="ENCFF002EMU",
        experiment="ENCSR000FDG",
        assay="ChIA-PET",
        target="H3K27ac",
        context_id="K562",
        assembly="hg19",
        file_type="tsv loops",
        url="https://www.encodeproject.org/files/ENCFF002EMU/@@download/ENCFF002EMU.tsv",
        expected_bytes=89_192,
        auto_download=True,
        attach_policy="download_only_liftover_required_before_attach",
        notes="K562 H3K27ac ChIA-PET loops are highly relevant but hg19; not attached without liftover.",
    ),
    ContactResource(
        resource_id="ENCFF725EXS",
        experiment="ENCSR479XDG",
        assay="intact Hi-C",
        target="untargeted",
        context_id="K562",
        assembly="GRCh38",
        file_type="hic contact matrix",
        url="https://www.encodeproject.org/files/ENCFF725EXS/@@download/ENCFF725EXS.hic",
        expected_bytes=35_846_276_271,
        auto_download=False,
        attach_policy="manual_large_matrix_not_downloaded",
        notes="Large .hic matrix; manual approval required.",
    ),
)


def _resource_manifest(download_dir: Path) -> pd.DataFrame:
    rows = []
    for resource in RESOURCES:
        local_path = download_dir / Path(resource.url).name
        rows.append(
            {
                **resource.__dict__,
                "local_path": str(local_path),
                "download_status": "present" if local_path.exists() else "not_downloaded",
                "local_bytes": int(local_path.stat().st_size) if local_path.exists() else 0,
                "sha256": sha256_file(local_path) if local_path.exists() else "",
            }
        )
    return pd.DataFrame(rows)


def _download_small_resources(config: V32EvidenceRescueConfig, download_dir: Path) -> pd.DataFrame:
    download_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for resource in RESOURCES:
        local_path = download_dir / Path(resource.url).name
        status = "manual_only_large_not_downloaded"
        if resource.auto_download and resource.expected_bytes <= config.max_auto_download_bytes:
            if not local_path.exists():
                req = urllib.request.Request(
                    resource.url,
                    headers={"User-Agent": "rpfm-v3.2b-evidence-rescue"},
                )
                with urllib.request.urlopen(req, timeout=120) as response, local_path.open("wb") as out:
                    shutil.copyfileobj(response, out)
            status = "downloaded_or_present"
        rows.append(
            {
                **resource.__dict__,
                "local_path": str(local_path),
                "download_status": status,
                "local_exists": local_path.exists(),
                "local_bytes": int(local_path.stat().st_size) if local_path.exists() else 0,
                "sha256": sha256_file(local_path) if local_path.exists() else "",
            }
        )
    return pd.DataFrame(rows)


def _load_candidates(config: V32EvidenceRescueConfig) -> pd.DataFrame:
    path = config.v3_1_root / "encode_re2g_v3_1_candidates.parquet"
    frame = pd.read_parquet(path)
    required = ["variant_id", "element_id", "gene_id", "gene_symbol", "chromStart", "chromEnd", "startTSS"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"V3.2b candidate table missing required columns: {missing}")
    out = frame.copy()
    out["query_id"] = out.get("query_id", out.variant_id).astype(str)
    out["context_id"] = out.get("context_id", out.get("cell_type", "unknown_context")).astype(str)
    out["chrom"] = out.get("chrom", out.variant_id.str.split(":").str[0]).astype(str)
    out["element_start"] = pd.to_numeric(out.chromStart, errors="coerce").astype("Int64")
    out["element_end"] = pd.to_numeric(out.chromEnd, errors="coerce").astype("Int64")
    out["tss"] = pd.to_numeric(out.startTSS, errors="coerce").astype("Int64")
    out["label"] = pd.to_numeric(out.get("label", 0), errors="coerce").fillna(0).astype(int)
    out["label_status"] = out.get("label_status", np.where(out.label.eq(1), "positive", "assayed_nonhit")).astype(str)
    return out.dropna(subset=["element_start", "element_end", "tss"]).copy()


def _parse_bedpe(path: Path, resource_id: str) -> pd.DataFrame:
    opener = gzip.open if path.suffix == ".gz" else open
    rows = []
    with opener(path, "rt") as handle:
        for line in handle:
            if not line or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 6:
                continue
            try:
                rows.append(
                    {
                        "resource_id": resource_id,
                        "chrom1": fields[0],
                        "start1": int(float(fields[1])),
                        "end1": int(float(fields[2])),
                        "chrom2": fields[3],
                        "start2": int(float(fields[4])),
                        "end2": int(float(fields[5])),
                        "loop_score": float(fields[6]) if len(fields) > 6 and _is_number(fields[6]) else 1.0,
                    }
                )
            except ValueError:
                continue
    return pd.DataFrame(rows)


def _is_number(value: str) -> bool:
    try:
        float(value)
        return True
    except ValueError:
        return False


def _overlaps(start: np.ndarray, end: np.ndarray, query_start: int, query_end: int) -> np.ndarray:
    return (start < query_end) & (end > query_start)


def _attach_bedpe_loops(
    candidates: pd.DataFrame,
    loops: pd.DataFrame,
    resource: ContactResource,
    promoter_window_bp: int,
) -> pd.DataFrame:
    if loops.empty:
        return pd.DataFrame()
    rows = []
    loops = loops.loc[loops.chrom1.eq(loops.chrom2)].copy()
    for chrom, cand_chr in candidates.loc[candidates.context_id.eq(resource.context_id)].groupby("chrom", sort=False):
        loop_chr = loops.loc[loops.chrom1.eq(chrom)]
        if loop_chr.empty:
            continue
        start1 = loop_chr.start1.to_numpy(int)
        end1 = loop_chr.end1.to_numpy(int)
        start2 = loop_chr.start2.to_numpy(int)
        end2 = loop_chr.end2.to_numpy(int)
        scores = loop_chr.loop_score.to_numpy(float)
        for row in cand_chr.itertuples(index=False):
            elem_start = int(row.element_start)
            elem_end = int(row.element_end)
            promoter_start = max(0, int(row.tss) - promoter_window_bp)
            promoter_end = int(row.tss) + promoter_window_bp + 1
            mask = (
                _overlaps(start1, end1, elem_start, elem_end)
                & _overlaps(start2, end2, promoter_start, promoter_end)
            ) | (
                _overlaps(start2, end2, elem_start, elem_end)
                & _overlaps(start1, end1, promoter_start, promoter_end)
            )
            if mask.any():
                rows.append(
                    {
                        "variant_id": row.variant_id,
                        "element_id": row.element_id,
                        "gene_id": row.gene_id,
                        "gene_symbol": row.gene_symbol,
                        "query_id": row.query_id,
                        "context_id": row.context_id,
                        "label_status": row.label_status,
                        "label": int(row.label),
                        "resource_id": resource.resource_id,
                        "assay": resource.assay,
                        "target": resource.target,
                        "assembly": resource.assembly,
                        "attach_policy": resource.attach_policy,
                        "loop_count": int(mask.sum()),
                        "loop_score_sum": float(scores[mask].sum()),
                        "loop_score_max": float(scores[mask].max()),
                    }
                )
    return pd.DataFrame(rows)


def _attach_local_fulco_hic_canary(
    candidates: pd.DataFrame,
    config: V32EvidenceRescueConfig,
) -> pd.DataFrame:
    bedgraph_dir = (
        config.storage_root
        / "raw"
        / "training"
        / "fulco2019"
        / "ABC-Enhancer-Gene-Prediction-NG2019"
        / "example"
        / "input_data"
        / "HiC"
        / "bedgraph"
    )
    if not bedgraph_dir.exists():
        return pd.DataFrame()
    by_symbol = {path.name.split("_chr")[0]: path for path in bedgraph_dir.glob("*.bg.gz")}
    rows = []
    subset = candidates.loc[
        candidates.context_id.eq("K562") & candidates.gene_symbol.astype(str).isin(by_symbol)
    ].copy()
    for gene_symbol, group in subset.groupby("gene_symbol", sort=False):
        path = by_symbol[str(gene_symbol)]
        intervals = _read_bedgraph_intervals(path)
        if intervals.empty:
            continue
        for row in group.itertuples(index=False):
            same_chrom = intervals.loc[intervals.chrom.eq(row.chrom)]
            if same_chrom.empty:
                continue
            mask = _overlaps(
                same_chrom.start.to_numpy(int),
                same_chrom.end.to_numpy(int),
                int(row.element_start),
                int(row.element_end),
            )
            if mask.any():
                scores = same_chrom.score.to_numpy(float)[mask]
                rows.append(
                    {
                        "variant_id": row.variant_id,
                        "element_id": row.element_id,
                        "gene_id": row.gene_id,
                        "gene_symbol": row.gene_symbol,
                        "query_id": row.query_id,
                        "context_id": row.context_id,
                        "label_status": row.label_status,
                        "label": int(row.label),
                        "resource_id": "LOCAL_FULCO_ABC_EXAMPLE_HIC_BEDGRAPH",
                        "assay": "Hi-C bedgraph",
                        "target": "gene-centered",
                        "assembly": "hg19_or_source_example",
                        "attach_policy": "local_canary_not_primary",
                        "loop_count": int(mask.sum()),
                        "loop_score_sum": float(scores.sum()),
                        "loop_score_max": float(scores.max()),
                    }
                )
    return pd.DataFrame(rows)


def _read_bedgraph_intervals(path: Path) -> pd.DataFrame:
    rows = []
    with gzip.open(path, "rt") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 4:
                continue
            try:
                score = float(fields[3])
            except ValueError:
                continue
            if score <= 0:
                continue
            rows.append(
                {
                    "chrom": fields[0],
                    "start": int(fields[1]),
                    "end": int(fields[2]),
                    "score": score,
                }
            )
    return pd.DataFrame(rows)


def _primary_rescued_contacts(rescued: pd.DataFrame) -> pd.DataFrame:
    if rescued.empty:
        return rescued.copy()
    frame = rescued.copy()
    frame["assembly"] = frame.get("assembly", "").astype(str)
    frame["attach_policy"] = frame.get("attach_policy", "").astype(str)
    return frame.loc[
        frame.assembly.eq("GRCh38")
        & frame.attach_policy.eq("element_anchor_to_gene_promoter_anchor")
    ].copy()


def _coverage_from_rescued(rescued: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    rows = []
    all_pairs = candidates[["variant_id", "gene_id", "label", "label_status", "context_id"]].drop_duplicates()
    rescued_pairs = rescued[["variant_id", "gene_id"]].drop_duplicates() if not rescued.empty else pd.DataFrame(columns=["variant_id", "gene_id"])
    all_pairs = all_pairs.merge(
        rescued_pairs.assign(rescued_contact=True),
        on=["variant_id", "gene_id"],
        how="left",
    )
    all_pairs["rescued_contact"] = all_pairs.rescued_contact.fillna(False)
    for context, group in all_pairs.groupby("context_id", sort=False):
        positive = group.label.eq(1)
        nonhit = group.label_status.eq("assayed_nonhit")
        rows.append(
            {
                "context_id": context,
                "pair_count": int(len(group)),
                "positive_pair_count": int(positive.sum()),
                "assayed_nonhit_pair_count": int(nonhit.sum()),
                "rescued_contact_pair_count": int(group.rescued_contact.sum()),
                "rescued_contact_positive_count": int((group.rescued_contact & positive).sum()),
                "rescued_contact_nonhit_count": int((group.rescued_contact & nonhit).sum()),
                "rescued_contact_pair_fraction": float(group.rescued_contact.mean()) if len(group) else 0.0,
                "coverage_gate_status": (
                    "PASS"
                    if int((group.rescued_contact & positive).sum()) >= 50
                    and int((group.rescued_contact & nonhit).sum()) >= 200
                    else "STILL_INSUFFICIENT"
                ),
            }
        )
    return pd.DataFrame(rows)


def _label_inventory(config: V32EvidenceRescueConfig) -> pd.DataFrame:
    candidates = [
        config.storage_root / "processed" / "v3_1_residual_decontamination_20260628" / "encode_re2g_v3_1_candidates.parquet",
        config.storage_root / "interim" / "training" / "fulco2019_v1_20260624" / "fulco_training_pairs.parquet",
        config.storage_root / "interim" / "training" / "fulco2019_nasser_k562_v1_20260624" / "fulco_training_pairs.parquet",
        config.storage_root / "processed" / "validation" / "gasperini2019_sealed_v1_20260624" / "gasperini_evaluation_pairs.parquet",
        config.storage_root / "processed" / "v2_sting_benchmark_20260625" / "label_registry_sting.parquet",
    ]
    rows = []
    for path in candidates:
        if not path.exists():
            rows.append({"path": str(path), "exists": False})
            continue
        frame = pd.read_parquet(path)
        label_col = "label_status" if "label_status" in frame.columns else None
        label = pd.to_numeric(frame.get("label", pd.Series(0, index=frame.index)), errors="coerce").fillna(0)
        nonhit = (
            frame[label_col].astype(str).eq("assayed_nonhit")
            if label_col
            else label.eq(0)
        )
        rows.append(
            {
                "path": str(path),
                "exists": True,
                "rows": int(len(frame)),
                "query_count": int(frame.get("variant_id", frame.get("query_id", pd.Series(index=frame.index))).nunique()),
                "positive_count": int(label.eq(1).sum()),
                "assayed_nonhit_count": int(nonhit.sum()),
                "has_explicit_label_status": bool(label_col),
                "candidate_use": "label_denominator_candidate",
            }
        )
    return pd.DataFrame(rows)


def _load_v3_1_scores(config: V32EvidenceRescueConfig) -> pd.DataFrame:
    model_dir = config.v3_1_root / "models" / "contact_context_primary"
    frames = []
    for filename in ("oof_scores.parquet", "heldout_scores.parquet"):
        path = model_dir / filename
        if path.exists():
            frames.append(pd.read_parquet(path))
    if not frames:
        return pd.DataFrame()
    return _normalize_candidate_frame(pd.concat(frames, ignore_index=True))


def _audit_one_contact_source(scores: pd.DataFrame, rescued: pd.DataFrame, source: str) -> dict[str, Any]:
    if source == "ALL_PRIMARY":
        subset = rescued
    else:
        subset = rescued.loc[rescued.resource_id.eq(source)]
    if subset.empty or scores.empty:
        return {
            "source": source,
            "assay": "",
            "target": "",
            "source_pair_count": 0,
            "source_positive_count": 0,
            "source_nonhit_count": 0,
            "nonzero_rate": 0.0,
            "correlation_with_distance": np.nan,
            "residual_label_correlation_after_s0_cal": np.nan,
            "conditional_delta_auprc": np.nan,
            "distance_bin_matched_delta_auprc": np.nan,
            "conditional_delta_log_loss": np.nan,
            "conditional_delta_brier": np.nan,
        }
    summary = (
        subset.groupby(["variant_id", "gene_id"], sort=False)
        .agg(loop_score_sum=("loop_score_sum", "sum"))
        .reset_index()
    )
    frame = scores.merge(summary, on=["variant_id", "gene_id"], how="left")
    frame["source_contact_log1p"] = np.log1p(
        pd.to_numeric(frame.loop_score_sum, errors="coerce").fillna(0.0).clip(lower=0.0)
    )
    feature = frame.source_contact_log1p
    residual = frame.label.astype(float) - _sigmoid(frame.baseline_calibrated_score.to_numpy(float))
    delta_auprc, delta_ll, delta_brier = _fit_logistic_delta(
        frame.label,
        frame.baseline_calibrated_score,
        feature,
    )
    matched_delta = _distance_bin_matched_delta(frame, "source_contact_log1p")
    nonzero = feature.gt(0.0)
    nonhit = frame.label_status.eq("assayed_nonhit")
    meta = subset.iloc[0]
    return {
        "source": source,
        "assay": str(meta.get("assay", "")) if source != "ALL_PRIMARY" else "mixed_primary",
        "target": str(meta.get("target", "")) if source != "ALL_PRIMARY" else "mixed_primary",
        "source_pair_count": int(nonzero.sum()),
        "source_positive_count": int((nonzero & frame.label.eq(1)).sum()),
        "source_nonhit_count": int((nonzero & nonhit).sum()),
        "nonzero_rate": float(nonzero.mean()) if len(frame) else 0.0,
        "correlation_with_distance": _pearson(feature, frame.distance_log1p_abs),
        "residual_label_correlation_after_s0_cal": _pearson(
            feature,
            pd.Series(residual, index=frame.index),
        ),
        "conditional_delta_auprc": delta_auprc,
        "distance_bin_matched_delta_auprc": matched_delta,
        "conditional_delta_log_loss": delta_ll,
        "conditional_delta_brier": delta_brier,
    }


def _contact_source_feature_audit(
    primary_rescued: pd.DataFrame,
    config: V32EvidenceRescueConfig,
) -> pd.DataFrame:
    scores = _load_v3_1_scores(config)
    if primary_rescued.empty or scores.empty:
        return pd.DataFrame()
    rows = [_audit_one_contact_source(scores, primary_rescued, "ALL_PRIMARY")]
    for source in sorted(primary_rescued.resource_id.astype(str).unique()):
        rows.append(_audit_one_contact_source(scores, primary_rescued, source))
    return pd.DataFrame(rows)


def _decision(
    rescued: pd.DataFrame,
    primary_rescued: pd.DataFrame,
    coverage: pd.DataFrame,
) -> dict[str, Any]:
    total_pos = int(coverage.rescued_contact_positive_count.sum()) if not coverage.empty else 0
    total_nonhit = int(coverage.rescued_contact_nonhit_count.sum()) if not coverage.empty else 0
    status = (
        "CONTACT_RESCUE_READY_FOR_V3_2_RERUN"
        if total_pos >= 50 and total_nonhit >= 200
        else "CONTACT_RESCUE_STILL_INSUFFICIENT"
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "phase": "V3.2b Contact/Label Evidence Rescue",
        "decision": status,
        "rescued_contact_pair_count": int(len(rescued)),
        "primary_rescued_contact_pair_count": int(len(primary_rescued)),
        "rescued_contact_positive_count": total_pos,
        "rescued_contact_nonhit_count": total_nonhit,
        "auto_download_policy": "small_processed_files_only_no_large_matrices",
        "large_files_not_downloaded": True,
        "next_action": (
            "rerun_v3_2_identifiability_with_rescued_contact"
            if status == "CONTACT_RESCUE_READY_FOR_V3_2_RERUN"
            else "manual_download_or_liftover_task_matched_contact_resources"
        ),
        "claim_boundary": {
            "not_a_performance_evaluation": True,
            "not_training_or_tuning": True,
            "primary_excludes_architectural_ctcf_and_local_hg19_canary": True,
            "hg19_h3k27ac_chiapet_not_attached_without_liftover": True,
        },
    }


def _write_report(
    output: Path,
    decision: dict[str, Any],
    coverage: pd.DataFrame,
    all_coverage: pd.DataFrame,
    source_audit: pd.DataFrame,
    resources: pd.DataFrame,
    labels: pd.DataFrame,
) -> None:
    text = f"""# V3.2b contact and label evidence rescue

Decision: `{decision["decision"]}`

This rescue run downloads only small official processed loop files and scans
local label/contact resources. It does not download large `.hic` matrices or
raw pairs files, and it does not train or tune any model.

## Final decision

```json
{json.dumps(_json_safe(decision), allow_nan=False, indent=2, sort_keys=True)}
```

## Primary task-matched rescued contact coverage

Primary excludes architectural CTCF loops and local hg19 canary evidence.

```text
{coverage.to_string(index=False) if not coverage.empty else "no rescued contacts"}
```

## All rescued contact coverage, including sensitivity-only resources

```text
{all_coverage.to_string(index=False) if not all_coverage.empty else "no rescued contacts"}
```

## Primary contact source-level residual audit

```text
{source_audit.to_string(index=False) if not source_audit.empty else "source audit unavailable"}
```

## External contact resources

```text
{resources.to_string(index=False)}
```

## Local label denominator inventory

```text
{labels.to_string(index=False)}
```
"""
    (output / "v3_2b_contact_label_rescue_report.md").write_text(text, encoding="utf-8")


def run_v3_2_contact_label_rescue(
    config: V32EvidenceRescueConfig,
    command: list[str] | None = None,
) -> dict[str, Any]:
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    download_dir = config.storage_root / "raw" / "regulatory" / "encode_k562_contact_v3_2b"
    resources = _download_small_resources(config, download_dir)
    candidates = _load_candidates(config)
    rescued_parts = []
    for resource in RESOURCES:
        if resource.assembly != "GRCh38" or "bedpe" not in resource.file_type or not resource.auto_download:
            continue
        local_path = download_dir / Path(resource.url).name
        if not local_path.exists():
            continue
        loops = _parse_bedpe(local_path, resource.resource_id)
        attached = _attach_bedpe_loops(candidates, loops, resource, config.promoter_window_bp)
        if not attached.empty:
            rescued_parts.append(attached)
    local_canary = _attach_local_fulco_hic_canary(candidates, config)
    if not local_canary.empty:
        rescued_parts.append(local_canary)
    rescued = pd.concat(rescued_parts, ignore_index=True) if rescued_parts else pd.DataFrame()
    primary_rescued = _primary_rescued_contacts(rescued)
    coverage = _coverage_from_rescued(primary_rescued, candidates)
    all_coverage = _coverage_from_rescued(rescued, candidates)
    source_audit = _contact_source_feature_audit(primary_rescued, config)
    label_inventory = _label_inventory(config)
    resource_manifest = _resource_manifest(download_dir)
    resource_manifest.to_csv(output / "v3_2b_external_contact_resource_manifest.tsv", sep="\t", index=False)
    resources.to_csv(output / "v3_2b_download_manifest.tsv", sep="\t", index=False)
    rescued.to_parquet(output / "v3_2b_rescued_contact_pair_scores.parquet", index=False)
    rescued.to_csv(output / "v3_2b_rescued_contact_pair_scores.tsv", sep="\t", index=False)
    primary_rescued.to_parquet(output / "v3_2b_primary_contact_pair_scores.parquet", index=False)
    primary_rescued.to_csv(output / "v3_2b_primary_contact_pair_scores.tsv", sep="\t", index=False)
    coverage.to_csv(output / "v3_2b_rescued_contact_coverage_audit.tsv", sep="\t", index=False)
    all_coverage.to_csv(output / "v3_2b_all_contact_coverage_audit.tsv", sep="\t", index=False)
    source_audit.to_csv(output / "v3_2b_contact_source_feature_audit.tsv", sep="\t", index=False)
    label_inventory.to_csv(output / "v3_2b_label_denominator_inventory.tsv", sep="\t", index=False)
    decision = _decision(rescued, primary_rescued, coverage)
    (output / "v3_2b_contact_label_rescue_decision.json").write_text(
        json.dumps(_json_safe(decision), allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_report(
        output,
        decision,
        coverage,
        all_coverage,
        source_audit,
        resource_manifest,
        label_inventory,
    )
    write_manifest(
        create_run_manifest(
            command=command or [],
            config={
                "schema_version": SCHEMA_VERSION,
                "analysis": "v3_2b_contact_label_evidence_rescue",
                "v3_1_root": str(config.v3_1_root),
                "storage_root": str(config.storage_root),
                "promoter_window_bp": config.promoter_window_bp,
                "max_auto_download_bytes": config.max_auto_download_bytes,
            },
            input_paths=[config.v3_1_root / "encode_re2g_v3_1_candidates.parquet"],
            random_seed=config.seed,
        ),
        output / "provenance.json",
    )
    script = (
        Path(__file__).resolve().parents[3]
        / "workflow"
        / "scripts"
        / "run_v3_2_contact_label_rescue.py"
    )
    if script.exists():
        scripts = output / "scripts"
        scripts.mkdir(exist_ok=True)
        shutil.copy2(script, scripts / script.name)
    freeze_path = output / "v3_2b_freeze_manifest.json"
    freeze = {
        "schema_version": SCHEMA_VERSION,
        "freeze_id": "v3_2b_contact_label_rescue_20260628",
        "created_at_utc": now_utc(),
        "files": [
            {
                "relative_path": path.relative_to(output).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in sorted(output.rglob("*"))
            if path.is_file() and path != freeze_path
        ],
    }
    freeze_path.write_text(
        json.dumps(_json_safe(freeze), allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return decision
