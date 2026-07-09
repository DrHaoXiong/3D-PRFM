from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pysam

from rpfm.contracts.schema import SCHEMA_VERSION
from rpfm.errors import RPFMError


_COMPLEMENT = str.maketrans("ACGT", "TGCA")


def _progress(message: str) -> None:
    print(f"rpfm harmonize: {message}", file=sys.stderr, flush=True)


def normalize_chromosome(value: str | int) -> str:
    chrom = str(value).strip()
    if chrom.lower().startswith("chr"):
        chrom = chrom[3:]
    chrom = chrom.upper()
    if chrom == "M":
        chrom = "MT"
    allowed = {str(i) for i in range(1, 23)} | {"X", "Y", "MT"}
    if chrom not in allowed:
        raise ValueError(f"unsupported chromosome: {value!r}")
    return chrom


def chromosome_sort_key(value: str | int) -> int:
    chrom = normalize_chromosome(value)
    return int(chrom) if chrom.isdigit() else {"X": 23, "Y": 24, "MT": 25}[chrom]


def same_primary_chromosome(source: str | int, target: str | int) -> bool:
    return normalize_chromosome(source) == normalize_chromosome(target)


def reverse_complement(allele: str) -> str:
    value = allele.upper()
    if not value or any(base not in "ACGT" for base in value):
        raise ValueError(f"allele is not a DNA sequence: {allele!r}")
    return value.translate(_COMPLEMENT)[::-1]


def is_palindromic(ref: str, alt: str) -> bool:
    pair = {ref.upper(), alt.upper()}
    return pair in ({"A", "T"}, {"C", "G"})


def orient_alleles_to_reference(
    effect_allele: str,
    other_allele: str,
    reference_at_effect_length: str,
    reference_at_other_length: str,
) -> tuple[str, str, str, str, bool, bool] | None:
    """Return REF, ALT, EA, OA, effect-is-ALT and source-strand-flip.

    Direct alleles are preferred over their reverse complements. A result is
    returned only when exactly one of the two unequal alleles matches GRCh37.
    """

    effect = effect_allele.upper()
    other = other_allele.upper()
    for strand_flip in (False, True):
        ea = reverse_complement(effect) if strand_flip else effect
        oa = reverse_complement(other) if strand_flip else other
        effect_matches = ea == reference_at_effect_length.upper()
        other_matches = oa == reference_at_other_length.upper()
        if effect_matches == other_matches:
            continue
        if effect_matches:
            return ea, oa, ea, oa, False, strand_flip
        return oa, ea, ea, oa, True, strand_flip
    return None


def orient_declared_ref_alt(
    effect_allele: str,
    other_allele: str,
    source_ref: str,
    source_alt: str,
    reference_at_ref_length: str,
) -> tuple[str, str, str, str, bool, bool] | None:
    """Orient a source-declared REF/ALT pair and preserve effect-allele identity."""

    original = tuple(value.upper() for value in (effect_allele, other_allele, source_ref, source_alt))
    for strand_flip in (False, True):
        ea, oa, ref, alt = (
            tuple(reverse_complement(value) for value in original) if strand_flip else original
        )
        if ref != reference_at_ref_length.upper():
            continue
        if sorted((ea, oa)) != sorted((ref, alt)):
            continue
        return ref, alt, ea, oa, ea == alt, strand_flip
    return None


HARMONIZATION_FIELDS = [
    pa.field("grch37_ref", pa.string()),
    pa.field("grch37_alt", pa.string()),
    pa.field("grch37_reference_match", pa.bool_(), nullable=False),
    pa.field("source_strand_flip", pa.bool_(), nullable=False),
    pa.field("liftover_strand", pa.string()),
    pa.field("grch38_chrom", pa.string()),
    pa.field("grch38_pos", pa.int64()),
    pa.field("grch38_ref", pa.string()),
    pa.field("grch38_alt", pa.string()),
    pa.field("effect_allele_grch38", pa.string()),
    pa.field("other_allele_grch38", pa.string()),
    pa.field("effect_is_alt", pa.bool_()),
    pa.field("grch38_reference_match", pa.bool_(), nullable=False),
    pa.field("normalization_changed", pa.bool_(), nullable=False),
    pa.field("normalized_variant_id", pa.string()),
    pa.field("target_duplicate", pa.bool_(), nullable=False),
    pa.field("harmonization_pass", pa.bool_(), nullable=False),
    pa.field("harmonization_reasons", pa.string(), nullable=False),
]


def _reference_windows(
    frame: pd.DataFrame, fasta: pysam.FastaFile, *, chrom_column: str, pos_column: str
) -> dict[tuple[str, int], str]:
    sequences: dict[tuple[str, int], str] = {}
    for chrom, group in frame.groupby(chrom_column, sort=False):
        contig = f"chr{normalize_chromosome(chrom)}"
        positions = group[pos_column].astype(int)
        max_length = int(
            np.maximum(
                group["effect_allele"].str.len().to_numpy(),
                group["other_allele"].str.len().to_numpy(),
            ).max()
        )
        start = int(positions.min()) - 1
        end = int(positions.max()) - 1 + max_length
        block = fasta.fetch(contig, start, end).upper()
        for index, position in zip(group.index, positions):
            offset = int(position) - 1 - start
            sequences[(str(index), 0)] = block[offset : offset + len(frame.at[index, "effect_allele"])]
            sequences[(str(index), 1)] = block[offset : offset + len(frame.at[index, "other_allele"])]
    return sequences


def _orient_grch37(frame: pd.DataFrame, fasta: pysam.FastaFile) -> pd.DataFrame:
    result = frame.copy()
    windows = _reference_windows(result, fasta, chrom_column="chrom", pos_column="pos")
    columns: dict[str, list[object]] = {
        "grch37_ref": [],
        "grch37_alt": [],
        "ea37": [],
        "oa37": [],
        "effect_is_alt": [],
        "source_strand_flip": [],
        "grch37_reference_match": [],
    }
    for index, row in result.iterrows():
        if row.get("source_ref_alt_status", "not_provided") == "provided":
            source_ref = str(row["source_ref"])
            reference = (
                windows[(str(index), 0)]
                if len(source_ref) == len(str(row["effect_allele"]))
                else windows[(str(index), 1)]
            )
            oriented = orient_declared_ref_alt(
                str(row["effect_allele"]),
                str(row["other_allele"]),
                source_ref,
                str(row["source_alt"]),
                reference,
            )
        else:
            oriented = orient_alleles_to_reference(
                str(row["effect_allele"]),
                str(row["other_allele"]),
                windows[(str(index), 0)],
                windows[(str(index), 1)],
            )
        if oriented is None:
            values = (None, None, None, None, None, False, False)
        else:
            values = (*oriented[:5], oriented[5], True)
        for name, value in zip(columns, values):
            columns[name].append(value)
    for name, values in columns.items():
        result[name] = values
    return result


def _run_liftover(
    frame: pd.DataFrame,
    *,
    chain_path: Path,
    liftover_binary: str,
    work_dir: Path,
) -> tuple[dict[int, tuple[str, int, int, str]], set[int], set[int], set[int]]:
    bed = work_dir / "source.bed"
    mapped = work_dir / "mapped.bed"
    unmapped = work_dir / "unmapped.bed"
    eligible = frame[frame["grch37_reference_match"]]
    if eligible.empty:
        return {}, set(), set(), set()
    with bed.open("w", encoding="utf-8") as handle:
        for row in eligible.itertuples(index=False):
            start = int(row.pos) - 1
            end = start + len(row.grch37_ref)
            handle.write(f"chr{row.chrom}\t{start}\t{end}\t{row.rpfm_row_id}\t0\t+\n")

    completed = subprocess.run(
        [
            liftover_binary,
            "-minMatch=1.0",
            "-multiple",
            str(bed),
            str(chain_path),
            str(mapped),
            str(unmapped),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RPFMError(
            f"liftOver failed with exit code {completed.returncode}: "
            f"{completed.stderr.strip()}"
        )
    raw_mappings: defaultdict[int, list[tuple[str, int, int, str]]] = defaultdict(list)
    if mapped.exists():
        with mapped.open("r", encoding="utf-8") as handle:
            for line in handle:
                chrom, start, end, row_id, _score, strand = line.rstrip().split("\t")[:6]
                raw_mappings[int(row_id)].append((chrom, int(start), int(end), strand))
    unique, multiple, non_primary = _classify_liftover_mappings(raw_mappings)
    attempted = set(int(value) for value in eligible["rpfm_row_id"])
    missing = attempted - set(raw_mappings)
    return unique, multiple, missing, non_primary


def _classify_liftover_mappings(
    mappings: dict[int, list[tuple[str, int, int, str]]],
) -> tuple[dict[int, tuple[str, int, int, str]], set[int], set[int]]:
    """Separate unique primary mappings from ambiguous and non-primary targets."""

    unique: dict[int, tuple[str, int, int, str]] = {}
    multiple: set[int] = set()
    non_primary: set[int] = set()
    for row_id, values in mappings.items():
        if len(values) != 1:
            multiple.add(row_id)
            continue
        chrom, start, end, strand = values[0]
        try:
            primary_chrom = normalize_chromosome(chrom)
        except ValueError:
            non_primary.add(row_id)
            continue
        unique[row_id] = (primary_chrom, start, end, strand)
    return unique, multiple, non_primary


def _target_reference_check(frame: pd.DataFrame, fasta: pysam.FastaFile) -> pd.DataFrame:
    result = frame.copy()
    result["grch38_reference_match"] = False
    eligible = result[result["grch38_chrom"].notna()].copy()
    for chrom, group in eligible.groupby("grch38_chrom", sort=False):
        positions = group["grch38_pos"].astype(int)
        max_length = int(group["pre_ref38"].str.len().max())
        start = int(positions.min()) - 1
        end = int(positions.max()) - 1 + max_length
        block = fasta.fetch(f"chr{chrom}", start, end).upper()
        for index, position in zip(group.index, positions):
            offset = int(position) - 1 - start
            expected = str(result.at[index, "pre_ref38"])
            observed = block[offset : offset + len(expected)]
            result.at[index, "grch38_reference_match"] = observed == expected
    return result


def _run_bcftools_norm(
    frame: pd.DataFrame,
    *,
    fasta_path: Path,
    bcftools_binary: str,
    work_dir: Path,
) -> dict[int, tuple[str, int, str, str]]:
    source = work_dir / "lifted.vcf"
    output = work_dir / "normalized.vcf"
    eligible = frame[frame["grch38_reference_match"]]
    if eligible.empty:
        return {}
    with source.open("w", encoding="utf-8") as handle:
        handle.write("##fileformat=VCFv4.2\n")
        with pysam.FastaFile(str(fasta_path)) as fasta:
            for chrom in sorted(
                eligible["grch38_chrom"].astype(str).unique(), key=chromosome_sort_key
            ):
                contig = f"chr{chrom}"
                handle.write(
                    f"##contig=<ID={contig},length={fasta.get_reference_length(contig)}>\n"
                )
        handle.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
        for row in eligible.itertuples(index=False):
            handle.write(
                f"chr{row.grch38_chrom}\t{row.grch38_pos}\t{row.rpfm_row_id}\t"
                f"{row.pre_ref38}\t{row.pre_alt38}\t.\tPASS\t.\n"
            )
    completed = subprocess.run(
        [
            bcftools_binary,
            "norm",
            "--check-ref",
            "e",
            "--fasta-ref",
            str(fasta_path),
            "--output-type",
            "v",
            "--output",
            str(output),
            str(source),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RPFMError(
            f"bcftools norm failed with exit code {completed.returncode}: "
            f"{completed.stderr.strip()}"
        )
    normalized: dict[int, tuple[str, int, str, str]] = {}
    with output.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            chrom, pos, row_id, ref, alt = line.rstrip().split("\t")[:5]
            normalized[int(row_id)] = (normalize_chromosome(chrom), int(pos), ref, alt)
    return normalized


def _append_reason(current: str, reason: str) -> str:
    return reason if not current else f"{current};{reason}"


def _harmonize_chunk(
    frame: pd.DataFrame,
    *,
    grch37_fasta: pysam.FastaFile,
    grch38_fasta: pysam.FastaFile,
    grch38_fasta_path: Path,
    chain_path: Path,
    liftover_binary: str,
    bcftools_binary: str,
    first_row_id: int,
) -> pd.DataFrame:
    result = frame.copy().reset_index(drop=True)
    result["rpfm_row_id"] = np.arange(
        first_row_id, first_row_id + len(result), dtype=np.int64
    )
    _progress(f"orienting {len(result)} variants to GRCh37 REF")
    result = _orient_grch37(result, grch37_fasta)
    result["harmonization_reasons"] = ""
    mismatch37 = ~result["grch37_reference_match"]
    result.loc[mismatch37, "harmonization_reasons"] = "grch37_reference_mismatch"

    result["liftover_strand"] = pd.NA
    result["grch38_chrom"] = pd.NA
    result["grch38_pos"] = pd.Series(pd.array([pd.NA] * len(result), dtype="Int64"))
    result["pre_ref38"] = pd.NA
    result["pre_alt38"] = pd.NA
    result["ea38"] = pd.NA
    result["oa38"] = pd.NA
    with tempfile.TemporaryDirectory(prefix="rpfm-harmonize-") as directory:
        work_dir = Path(directory)
        _progress("running liftOver")
        mappings, multiple, missing, non_primary = _run_liftover(
            result,
            chain_path=chain_path,
            liftover_binary=liftover_binary,
            work_dir=work_dir,
        )
        by_id = result.set_index("rpfm_row_id", drop=False)
        for row_id, (chrom, start, _end, strand) in mappings.items():
            index = int(by_id.index.get_loc(row_id))
            source_row = by_id.loc[row_id]
            if not same_primary_chromosome(source_row["chrom"], chrom):
                result.at[index, "harmonization_reasons"] = _append_reason(
                    result.at[index, "harmonization_reasons"],
                    "liftover_cross_chromosome",
                )
                continue
            ref = str(source_row["grch37_ref"])
            alt = str(source_row["grch37_alt"])
            ea = str(source_row["ea37"])
            oa = str(source_row["oa37"])
            if strand == "-":
                ref, alt, ea, oa = map(reverse_complement, (ref, alt, ea, oa))
            result.at[index, "liftover_strand"] = strand
            result.at[index, "grch38_chrom"] = chrom
            result.at[index, "grch38_pos"] = start + 1
            result.at[index, "pre_ref38"] = ref
            result.at[index, "pre_alt38"] = alt
            result.at[index, "ea38"] = ea
            result.at[index, "oa38"] = oa
        for row_id in multiple:
            index = int(by_id.index.get_loc(row_id))
            result.at[index, "harmonization_reasons"] = _append_reason(
                result.at[index, "harmonization_reasons"], "liftover_multiple_mapping"
            )
        for row_id in missing:
            index = int(by_id.index.get_loc(row_id))
            result.at[index, "harmonization_reasons"] = _append_reason(
                result.at[index, "harmonization_reasons"], "liftover_unmapped"
            )
        for row_id in non_primary:
            index = int(by_id.index.get_loc(row_id))
            result.at[index, "harmonization_reasons"] = _append_reason(
                result.at[index, "harmonization_reasons"],
                "liftover_non_primary_contig",
            )

        _progress("checking GRCh38 REF")
        result = _target_reference_check(result, grch38_fasta)
        mismatch38 = result["grch38_chrom"].notna() & ~result["grch38_reference_match"]
        result.loc[mismatch38, "harmonization_reasons"] = result.loc[
            mismatch38, "harmonization_reasons"
        ].map(lambda value: _append_reason(value, "grch38_reference_mismatch"))

        _progress("running bcftools norm")
        normalized = _run_bcftools_norm(
            result,
            fasta_path=grch38_fasta_path,
            bcftools_binary=bcftools_binary,
            work_dir=work_dir,
        )

    _progress("assembling normalized chunk")
    result["grch38_ref"] = pd.NA
    result["grch38_alt"] = pd.NA
    result["effect_allele_grch38"] = pd.NA
    result["other_allele_grch38"] = pd.NA
    result["normalization_changed"] = False
    result["normalized_variant_id"] = pd.NA
    by_id = result.set_index("rpfm_row_id", drop=False)
    for row_id, (chrom, pos, ref, alt) in normalized.items():
        index = int(by_id.index.get_loc(row_id))
        effect_is_alt = bool(result.at[index, "effect_is_alt"])
        pre_pos = int(result.at[index, "grch38_pos"])
        pre_ref = str(result.at[index, "pre_ref38"])
        pre_alt = str(result.at[index, "pre_alt38"])
        result.at[index, "grch38_chrom"] = chrom
        result.at[index, "grch38_pos"] = pos
        result.at[index, "grch38_ref"] = ref
        result.at[index, "grch38_alt"] = alt
        result.at[index, "effect_allele_grch38"] = alt if effect_is_alt else ref
        result.at[index, "other_allele_grch38"] = ref if effect_is_alt else alt
        result.at[index, "normalization_changed"] = (
            pos != pre_pos or ref != pre_ref or alt != pre_alt
        )
        result.at[index, "normalized_variant_id"] = f"{chrom}:{pos}:{ref}:{alt}"

    result["target_duplicate"] = False
    normalization_missing = result["grch38_reference_match"] & result[
        "normalized_variant_id"
    ].isna()
    result.loc[normalization_missing, "harmonization_reasons"] = result.loc[
        normalization_missing, "harmonization_reasons"
    ].map(lambda value: _append_reason(value, "normalization_failed"))
    result["harmonization_pass"] = result["harmonization_reasons"].eq("") & result[
        "normalized_variant_id"
    ].notna()
    return result.drop(
        columns=[
            "rpfm_row_id",
            "ea37",
            "oa37",
            "pre_ref38",
            "pre_alt38",
            "ea38",
            "oa38",
        ]
    )


def _duplicate_target_keys(path: Path) -> set[str]:
    duplicates: set[str] = set()
    for chrom in [*map(str, range(1, 23)), "X", "Y", "MT"]:
        table = pq.read_table(
            path,
            columns=["normalized_variant_id", "harmonization_pass"],
            filters=[("grch38_chrom", "=", chrom)],
        )
        frame = table.to_pandas()
        eligible = frame.loc[frame["harmonization_pass"], "normalized_variant_id"].dropna()
        duplicates.update(eligible[eligible.duplicated(keep=False)].astype(str))
    return duplicates


def harmonize_sumstats_file(
    input_path: str | Path,
    output_path: str | Path,
    report_path: str | Path,
    *,
    grch37_fasta_path: str | Path,
    grch38_fasta_path: str | Path,
    chain_path: str | Path,
    liftover_binary: str = "liftOver",
    bcftools_binary: str = "bcftools",
) -> dict[str, object]:
    source = Path(input_path)
    output = Path(output_path)
    report = Path(report_path)
    fasta37_path = Path(grch37_fasta_path)
    fasta38_path = Path(grch38_fasta_path)
    chain = Path(chain_path)
    for path in (source, fasta37_path, fasta38_path, chain):
        if not path.is_file():
            raise FileNotFoundError(path)
    for path in (output, report):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite harmonization output: {path}")
    if not fasta37_path.with_suffix(fasta37_path.suffix + ".fai").exists():
        pysam.faidx(str(fasta37_path))
    if not fasta38_path.with_suffix(fasta38_path.suffix + ".fai").exists():
        pysam.faidx(str(fasta38_path))

    output.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    provisional = output.with_suffix(output.suffix + ".provisional")
    rewritten = output.with_suffix(output.suffix + ".partial")
    for path in (provisional, rewritten):
        if path.exists():
            path.unlink()

    parquet = pq.ParquetFile(source)
    _progress(f"opened {source} with {parquet.num_row_groups} row groups")
    output_schema = pa.schema(
        list(parquet.schema_arrow) + HARMONIZATION_FIELDS,
        metadata={
            b"rpfm_table": b"harmonized_sumstats",
            b"rpfm_schema_version": SCHEMA_VERSION.encode("utf-8"),
            b"genome_build": b"GRCh38",
        },
    )
    writer = pq.ParquetWriter(provisional, output_schema, compression="zstd")
    next_row_id = 0
    try:
        with pysam.FastaFile(str(fasta37_path)) as fasta37, pysam.FastaFile(
            str(fasta38_path)
        ) as fasta38:
            for row_group in range(parquet.num_row_groups):
                _progress(f"reading row group {row_group + 1}/{parquet.num_row_groups}")
                table = parquet.read_row_group(row_group)
                table = table.filter(pc.equal(table["primary_analysis_pass"], True))
                if table.num_rows == 0:
                    continue
                _progress(f"row group retained {table.num_rows} primary variants")
                frame = table.to_pandas()
                checked = _harmonize_chunk(
                    frame,
                    grch37_fasta=fasta37,
                    grch38_fasta=fasta38,
                    grch38_fasta_path=fasta38_path,
                    chain_path=chain,
                    liftover_binary=liftover_binary,
                    bcftools_binary=bcftools_binary,
                    first_row_id=next_row_id,
                )
                next_row_id += len(checked)
                writer.write_table(
                    pa.Table.from_pandas(checked, schema=output_schema, preserve_index=False)
                )
    except Exception:
        writer.close()
        if provisional.exists():
            provisional.unlink()
        raise
    else:
        writer.close()

    duplicate_keys = _duplicate_target_keys(provisional)
    _progress(f"duplicate scan found {len(duplicate_keys)} normalized keys")
    provisional_file = pq.ParquetFile(provisional)
    writer = pq.ParquetWriter(rewritten, output_schema, compression="zstd")
    totals: Counter[str] = Counter()
    by_chromosome: defaultdict[str, Counter[str]] = defaultdict(Counter)
    try:
        for row_group in range(provisional_file.num_row_groups):
            frame = provisional_file.read_row_group(row_group).to_pandas()
            duplicate = frame["normalized_variant_id"].isin(duplicate_keys)
            frame.loc[duplicate, "target_duplicate"] = True
            frame.loc[duplicate, "harmonization_pass"] = False
            frame.loc[duplicate, "harmonization_reasons"] = frame.loc[
                duplicate, "harmonization_reasons"
            ].map(lambda value: _append_reason(value, "duplicate_after_normalization"))
            totals["rows"] += len(frame)
            totals["harmonization_pass"] += int(frame["harmonization_pass"].sum())
            totals["target_duplicate"] += int(duplicate.sum())
            totals["normalization_changed"] += int(frame["normalization_changed"].sum())
            totals["source_strand_flip"] += int(frame["source_strand_flip"].sum())
            for reasons in frame["harmonization_reasons"]:
                for reason in filter(None, str(reasons).split(";")):
                    totals[reason] += 1
            for chrom, group in frame.groupby("grch38_chrom", dropna=False):
                key = "UNMAPPED" if pd.isna(chrom) else str(chrom)
                by_chromosome[key]["rows"] += len(group)
                by_chromosome[key]["harmonization_pass"] += int(
                    group["harmonization_pass"].sum()
                )
            writer.write_table(
                pa.Table.from_pandas(frame, schema=output_schema, preserve_index=False)
            )
    except Exception:
        writer.close()
        if rewritten.exists():
            rewritten.unlink()
        raise
    else:
        writer.close()
        os.replace(rewritten, output)
        provisional.unlink()
    _progress(f"completed {output}")

    payload: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "input_path": str(source.resolve()),
        "output_path": str(output.resolve()),
        "grch37_fasta": str(fasta37_path.resolve()),
        "grch38_fasta": str(fasta38_path.resolve()),
        "chain": str(chain.resolve()),
        "liftover_binary": liftover_binary,
        "bcftools_binary": bcftools_binary,
        "totals": dict(totals),
        "by_chromosome": {key: dict(value) for key, value in sorted(by_chromosome.items())},
        "notes": [
            "only Stage-1 primary_analysis_pass variants are harmonized",
            "multiple and unmapped liftover results are excluded",
            "non-primary GRCh38 contig mappings are excluded",
            "cross-primary-chromosome mappings are excluded",
            "REF must match both GRCh37 and GRCh38 reference sequence",
            "bcftools norm performs target-build left alignment and minimal representation",
            "all duplicate normalized GRCh38 variant keys are excluded",
        ],
    }
    report.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload
