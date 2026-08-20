from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .timeline_position import TimelinePosition
from .gospel_source import GospelSource


@dataclass(frozen=True)
class EventReference:
    """Referência a um perícopa ou evento que contribui para uma entrada na linha do tempo."""

    pericope_id: str
    gospel_source: GospelSource
    timeline_position: Optional[TimelinePosition] = None

    def __post_init__(self) -> None:
        if not self.pericope_id:
            raise ValueError("pericope_id cannot be empty")
        if isinstance(self.gospel_source, str):  # type: ignore[unreachable]
            object.__setattr__(
                self,
                "gospel_source",
                GospelSource.from_string(self.gospel_source),
            )
