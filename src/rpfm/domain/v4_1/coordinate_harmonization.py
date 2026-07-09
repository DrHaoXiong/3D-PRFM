from __future__ import annotations

import re

import pandas as pd

from .config import V41IdentifiabilityDataRescueConfig
from .denominator_builder import V41BaseTables

COORD_RE = re.compile(r"^(chr[0-9XYM]+):([0-9]+)-([0-9]+)$")


def parse_interval(value: object) -> tuple[str, int | None, int | None, str]:
    text = str(value)
    match = COORD_RE.match(text)
    if not match:
        return "", None, None, "ambiguous_coordinate_string"
    start = int(match.group(2))
    end = int(match.group(3))
    if end <= start:
        return match.group(1), start, end, "invalid_interval"
    return match.group(1), start, end, "ok"


def build_coordinate_harmonization(
    config: V41IdentifiabilityDataRescueConfig,
    tables: V41BaseTables,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    if not tables.label_registry.empty:
        for row in tables.label_registry.drop_duplicates("query_id").itertuples(index=False):
            chrom, start, end, status = parse_interval(getattr(row, "element_id", ""))
            if not chrom and hasattr(row, "chromosome"):
                chrom = str(getattr(row, "chromosome"))
            rows.append(
                {
                    "entity_id": str(row.query_id),
                    "entity_type": "query_or_element",
                    "source_resource": "previous_v4_registry",
                    "source_build": config.canonical_build,
                    "canonical_build": config.canonical_build,
                    "chromosome": chrom,
                    "start": start,
                    "end": end,
                    "variant_id": str(getattr(row, "variant_id", "")),
                    "rsid": "",
                    "ref": "",
                    "alt": "",
                    "gene_id": "",
                    "gene_symbol": "",
                    "liftover_status": "not_required_same_build" if status == "ok" else "not_attempted",
                    "allele_harmonization_status": "not_variant_allele_record",
                    "coordinate_status": "PASS" if status == "ok" else "AMBIGUOUS",
                    "exclusion_reason": "" if status == "ok" else status,
                }
            )
        genes = tables.label_registry.drop_duplicates("gene_id")
        for row in genes.itertuples(index=False):
            rows.append(
                {
                    "entity_id": str(row.gene_id),
                    "entity_type": "gene",
                    "source_resource": "previous_v4_registry",
                    "source_build": config.canonical_build,
                    "canonical_build": config.canonical_build,
                    "chromosome": "",
                    "start": pd.NA,
                    "end": pd.NA,
                    "variant_id": "",
                    "rsid": "",
                    "ref": "",
                    "alt": "",
                    "gene_id": str(row.gene_id),
                    "gene_symbol": str(getattr(row, "gene_symbol", "")),
                    "liftover_status": "not_applicable_gene_symbol_registry",
                    "allele_harmonization_status": "not_variant_allele_record",
                    "coordinate_status": "PASS" if str(row.gene_id) else "AMBIGUOUS",
                    "exclusion_reason": "" if str(row.gene_id) else "missing_gene_id",
                }
            )
    entities = pd.DataFrame(rows)
    if entities.empty:
        report = pd.DataFrame(
            [
                {
                    "source_resource": "previous_v4_registry",
                    "entity_count": 0,
                    "pass_count": 0,
                    "ambiguous_count": 0,
                    "liftover_failure_count": 0,
                    "coordinate_harmonization_status": "NOT_EVALUABLE",
                }
            ]
        )
    else:
        report = (
            entities.groupby("source_resource", sort=False)
            .agg(
                entity_count=("entity_id", "size"),
                pass_count=("coordinate_status", lambda x: int((x == "PASS").sum())),
                ambiguous_count=("coordinate_status", lambda x: int((x != "PASS").sum())),
                liftover_failure_count=("liftover_status", lambda x: int(x.astype(str).str.contains("fail").sum())),
            )
            .reset_index()
        )
        report["coordinate_harmonization_status"] = report.ambiguous_count.eq(0).map(
            {True: "PASS", False: "PASS_WITH_AMBIGUOUS_ENTITIES"}
        )
    return report, entities
