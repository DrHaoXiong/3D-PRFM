from __future__ import annotations

from enum import StrEnum


class TraitTier(StrEnum):
    TIER_1A = "1A"
    TIER_1B = "1B"
    TIER_2 = "2"
    TIER_3 = "3"


_TRAIT_TIERS = {
    "platelet_count": TraitTier.TIER_1A,
    "lymphocyte_count": TraitTier.TIER_1A,
    "ibd": TraitTier.TIER_1B,
    "height": TraitTier.TIER_2,
    "schizophrenia": TraitTier.TIER_3,
    "diabetic_retinopathy": TraitTier.TIER_3,
}


def trait_tier(trait_id: str) -> TraitTier:
    try:
        return _TRAIT_TIERS[trait_id]
    except KeyError as exc:
        raise ValueError(f"trait tier is not registered: {trait_id}") from exc

