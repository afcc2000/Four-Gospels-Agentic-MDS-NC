from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Mapping, Sequence

from src.domain.services.types import ConsolidatedEventDraft, TemporalCluster


class IConsolidationService(ABC):
    """Serviço que cria narrativas unificadas a partir de clusters temporais."""

    @abstractmethod
    def extract_unique_details(self, cluster: TemporalCluster) -> Mapping[str, Sequence[str]]:
        """Extrai detalhes únicos de um cluster temporal para enriquecer a narrativa consolidada."""

    @abstractmethod
    def consolidate_cluster(self, cluster: TemporalCluster) -> ConsolidatedEventDraft:
        """Consolida um único rascunho de evento a partir do cluster fornecido."""

    @abstractmethod
    def consolidate(self, clusters: Sequence[TemporalCluster]) -> Sequence[ConsolidatedEventDraft]:
        """Consolida narrativas para todos os clusters fornecidos."""
