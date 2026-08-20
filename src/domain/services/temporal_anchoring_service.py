from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from src.domain.entities.pericope import Pericope
from src.domain.entities.timeline import Timeline
from src.domain.services.types import TemporalCluster
from src.domain.value_objects.timeline_position import TimelinePosition


class ITemporalAnchoringService(ABC):
    """Serviço que ancora perícopes em uma estrutura temporal coerente."""

    @abstractmethod
    def cluster_pericopes(self, pericopes: Sequence[Pericope]) -> Sequence[TemporalCluster]:
        """Agrupa perícopes relacionados temporalmente em clusters."""

    @abstractmethod
    def estimate_position(self, pericope: Pericope) -> TimelinePosition:
        """Estima a posição temporal de um pericope individualmente."""

    @abstractmethod
    def build_timeline(self, pericopes: Sequence[Pericope]) -> Timeline:
        """Constrói uma linha do tempo a partir dos perícopes fornecidos."""
