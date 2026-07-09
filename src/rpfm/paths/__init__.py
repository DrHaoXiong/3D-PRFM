"""Variant-element-gene-context candidate construction."""

from .candidates import CandidateGeneSet, build_candidate_gene_set
from .builder import (
    PathBuildResult,
    build_paths,
    distance_evidence,
    versionless_ensembl,
    write_path_build,
)
from .nasser import (
    NASSER_COLUMNS,
    canonical_symbol_map,
    expand_variant_overlaps,
    liftover_intervals,
    to_path_evidence,
)
from .javierre import (
    JAVIERRE_COLUMNS,
    JAVIERRE_CONTEXTS,
    expand_context_gene_links,
    to_pchic_path_evidence,
)
from .genes import extend_symbol_map_with_hgnc

__all__ = [
    "CandidateGeneSet",
    "PathBuildResult",
    "build_candidate_gene_set",
    "build_paths",
    "distance_evidence",
    "versionless_ensembl",
    "write_path_build",
    "NASSER_COLUMNS",
    "canonical_symbol_map",
    "expand_variant_overlaps",
    "liftover_intervals",
    "to_path_evidence",
    "JAVIERRE_COLUMNS",
    "JAVIERRE_CONTEXTS",
    "expand_context_gene_links",
    "to_pchic_path_evidence",
    "extend_symbol_map_with_hgnc",
]
