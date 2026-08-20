from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class CertaintyLevel(str, Enum):
    """Indicador qualitativo do nível de certeza de uma posição na linha do tempo."""

    EXACT = "exact"
    APPROXIMATE = "approximate"
    UNKNOWN = "unknown"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.value


@dataclass(frozen=True, order=True)
class TimelinePosition:
    """Representação imutável do posicionamento relativo de um evento no tempo."""

    sequence: int
    relative_day: Optional[int] = None
    certainty_level: CertaintyLevel = CertaintyLevel.UNKNOWN

    def __post_init__(self) -> None:
        if self.sequence < 0:
            raise ValueError("sequence cannot be negative")
        if self.relative_day is not None and self.relative_day < 0:
            raise ValueError("relative_day cannot be negative")

    def offset(self, delta: int) -> "TimelinePosition":
        """Retorna uma nova posição deslocada na linha do tempo pelo delta fornecido."""
        if delta == 0:
            return self
        return TimelinePosition(
            sequence=self.sequence + delta,
            relative_day=self.relative_day,
            certainty_level=self.certainty_level,
        )

    @classmethod
    def from_sequence(cls, sequence: int) -> "TimelinePosition":
        """Cria uma posição neutra na linha do tempo baseada apenas na sequência."""
        return cls(sequence=sequence, relative_day=None, certainty_level=CertaintyLevel.UNKNOWN)
