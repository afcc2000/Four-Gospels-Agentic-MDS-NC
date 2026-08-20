"""DTOs para o fluxo de ancoragem temporal entre evangelhos."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from src.domain.entities.pericope import Pericope
from src.domain.value_objects.gospel_source import GospelSource


@dataclass(frozen=True)
class TemporalAnchoringRequest:
    """Contexto necessário para comparar uma perícope com o resumo candidato."""

    candidate_source: GospelSource
    candidate_summary: Sequence[Pericope]
    target_source: GospelSource
    pericope: Pericope
    position_in_source: int