"""Signal-conditioned regulatory-path inference."""

from .aggregation import (
    AggregatedPathScores,
    LinearPathModel,
    aggregate_path_scores,
    write_toy_model,
)
from .context import context_support
from .distributions import distribution_entropy, temperature_softmax
from .probabilities import ReasonCodes, SignalInference, infer_signal
from .residual import (
    LinearScoreModel,
    V3ResidualModelArtifact,
    score_v3_candidates,
    v3_gene_scores,
)

__all__ = [
    "ReasonCodes",
    "SignalInference",
    "AggregatedPathScores",
    "LinearPathModel",
    "LinearScoreModel",
    "V3ResidualModelArtifact",
    "aggregate_path_scores",
    "context_support",
    "distribution_entropy",
    "infer_signal",
    "score_v3_candidates",
    "temperature_softmax",
    "v3_gene_scores",
    "write_toy_model",
]
