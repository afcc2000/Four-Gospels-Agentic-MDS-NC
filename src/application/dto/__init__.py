"""Data Transfer Objects trocados entre os agentes da pipeline."""

from .temporal_anchoring import TemporalAnchoringRequest
from .consolidation import ConsolidationRequest, ConsolidationResult, ConsolidatedText

__all__ = [
    "TemporalAnchoringRequest",
    "ConsolidationRequest",
    "ConsolidationResult",
    "ConsolidatedText",
]
