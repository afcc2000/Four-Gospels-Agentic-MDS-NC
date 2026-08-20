from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from src.domain.entities.pericope import Pericope


class ISemanticSimilarityService(ABC):
    """Serviço responsável por comparar perícopes evangélicos semanticamente."""

    @abstractmethod
    def embed(self, pericope: Pericope) -> Sequence[float]:
        """Retorna uma representação numérica que representa o pericope fornecido."""

    @abstractmethod
    def similarity(self, first: Pericope, second: Pericope) -> float:
        """Calcula a similaridade semântica entre dois perícopes."""

    @abstractmethod
    def is_similar(self, score: float) -> bool:
        """Retorna se a pontuação fornecida atende ao limiar configurado."""
