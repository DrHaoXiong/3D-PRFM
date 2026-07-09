"""Gene ranking, assignability, calibration, and leakage-safe cross-fitting."""

from .assignability import GeneRankingSummary, validate_assignability_training_rows
from .crossfit import crossfit_fingerprint, grouped_fold_assignment
from .crispr import (
    FULCO_MAIN_FEATURES,
    NASSER_DOMAIN_FEATURES,
    FulcoPreparationConfig,
    FulcoPreparationResult,
    prepare_fulco_workbook,
    write_fulco_preparation,
)
from .gene_ranker import summarize_gene_scores
from .offset import OffsetLogisticRegression
from .training import (
    ElementFirstTrainingResult,
    FrozenModelArtifact,
    TrainingConfig,
    train_element_first,
    write_training_result,
)

__all__ = [
    "GeneRankingSummary",
    "ElementFirstTrainingResult",
    "FrozenModelArtifact",
    "FULCO_MAIN_FEATURES",
    "NASSER_DOMAIN_FEATURES",
    "OffsetLogisticRegression",
    "FulcoPreparationConfig",
    "FulcoPreparationResult",
    "TrainingConfig",
    "crossfit_fingerprint",
    "grouped_fold_assignment",
    "prepare_fulco_workbook",
    "summarize_gene_scores",
    "train_element_first",
    "validate_assignability_training_rows",
    "write_training_result",
    "write_fulco_preparation",
]
