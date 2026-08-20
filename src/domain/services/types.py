from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Tuple

from src.domain.entities.pericope import Pericope
from src.domain.value_objects.timeline_position import TimelinePosition


class AnchoringDecision(str, Enum):
    """Decisão tomada após comparar uma perícope com o resumo candidato."""

    MATCH = "match"
    NEW_EVENT = "new_event"


@dataclass(frozen=True)
class TemporalCluster:
    """Grupo de perícopes identificados como eventos paralelos."""

    cluster_id: str
    pericopes: Tuple[Pericope, ...]
    representative_score: float

    def __post_init__(self) -> None:
        if not self.cluster_id:
            raise ValueError("cluster_id must not be empty")
        if not self.pericopes:
            raise ValueError("pericopes collection must not be empty")


@dataclass(frozen=True)
class ConsolidatedEventDraft:
    """Rascunho de um evento consolidado a partir de múltiplos perícopes."""

    event_id: str
    pericopes: Tuple[Pericope, ...]
    unified_description: str
    unique_details: Dict[str, Tuple[str, ...]]
    timeline_position: TimelinePosition

    def __post_init__(self) -> None:
        if not self.event_id:
            raise ValueError("event_id must not be empty")
        if not self.pericopes:
            raise ValueError("pericopes collection must not be empty")
        if not self.unified_description.strip():
            raise ValueError("unified_description must not be blank")
        if not self.unique_details:
            raise ValueError("unique_details map must not be empty")


@dataclass(frozen=True)
class ValidationFeedback:
    """Feedback estruturado resultante da validação de um evento consolidado."""

    event_id: str
    approved: bool
    comments: Tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.event_id:
            raise ValueError("event_id must not be empty")
        if self.approved and self.comments:
            raise ValueError("approved feedback should not include comments")


@dataclass(frozen=True)
class TemporalAnchoringResult:
    """Resultado da etapa de ancoragem temporal para uma única perícope."""

    decision: AnchoringDecision
    pericope: Pericope
    cluster: TemporalCluster | None = None
    candidate: Pericope | None = None

    def __post_init__(self) -> None:
        if self.decision == AnchoringDecision.MATCH and self.cluster is None:
            raise ValueError("cluster is required when decision is MATCH")
        if self.decision == AnchoringDecision.NEW_EVENT and self.cluster is not None:
            raise ValueError("cluster must be None when decision is NEW_EVENT")
