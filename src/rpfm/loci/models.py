from __future__ import annotations

from dataclasses import dataclass

from rpfm.ingest import normalize_chromosome


@dataclass(frozen=True)
class Locus:
    locus_id: str
    chrom: str
    start: int
    end: int
    variant_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "chrom", normalize_chromosome(self.chrom))
        if not self.locus_id:
            raise ValueError("locus_id must be non-empty")
        if self.start < 1 or self.end < self.start:
            raise ValueError("locus coordinates must satisfy 1 <= start <= end")
        if not self.variant_ids or len(set(self.variant_ids)) != len(self.variant_ids):
            raise ValueError("variant_ids must be non-empty and unique")

