from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from src.domain.services.types import ConsolidatedEventDraft, ValidationFeedback


class ICoherenceValidationService(ABC):
    """
    Serivço que assegura que eventos consolidados permaneçam coerentes e fiéis.
    """

    @abstractmethod
    def validate(self, event: ConsolidatedEventDraft) -> ValidationFeedback:
        """Valida um único evento consolidado e retorna feedback estruturado."""

    @abstractmethod
    def validate_many(self, events: Sequence[ConsolidatedEventDraft]) -> Sequence[ValidationFeedback]:
        """Valida múltiplos eventos retornando feedback para cada um deles."""
