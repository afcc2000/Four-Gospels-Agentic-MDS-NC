"""Implementação heurística do serviço de ancoragem temporal."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Sequence

from src.domain.entities.pericope import Pericope
from src.domain.entities.timeline import Timeline, TimelineEvent
from src.domain.services.temporal_anchoring_service import ITemporalAnchoringService
from src.domain.services.types import TemporalCluster
from src.domain.value_objects.event_reference import EventReference
from src.domain.value_objects.timeline_position import (
    CertaintyLevel,
    TimelinePosition,
)


class TemporalAnchoringService(ITemporalAnchoringService):
    """Agrupa perícopes e produz um esboço ordenado de eventos."""

    _CERTAINTY_WEIGHTS: Dict[CertaintyLevel, float] = {
        CertaintyLevel.EXACT: 1.0,
        CertaintyLevel.APPROXIMATE: 0.7,
        CertaintyLevel.UNKNOWN: 0.4,
    }
    _SUMMARY_CHAR_LIMIT = 240

    def cluster_pericopes(
        self,
        pericopes: Sequence[Pericope],
    ) -> Sequence[TemporalCluster]:
        if not pericopes:
            return []

        grouped: Dict[int, List[Pericope]] = defaultdict(list)
        for pericope in pericopes:
            key = self._resolve_sequence(pericope)
            grouped[key].append(pericope)

        clusters: List[TemporalCluster] = []
        for sequence_key, items in sorted(grouped.items(), key=lambda pair: pair[0]):
            ordered = tuple(self._sort_pericopes(items))
            score = self._calculate_cluster_score(ordered)
            cluster_id = self._build_cluster_id(sequence_key)
            clusters.append(
                TemporalCluster(
                    cluster_id=cluster_id,
                    pericopes=ordered,
                    representative_score=score,
                )
            )
        return clusters

    def estimate_position(self, pericope: Pericope) -> TimelinePosition:
        if pericope.timeline_position:
            return pericope.timeline_position

        sequence = max(pericope.narrative_sequence, 0)
        relative_day = pericope.narrative_sequence or None
        certainty = CertaintyLevel.APPROXIMATE if sequence else CertaintyLevel.UNKNOWN
        return TimelinePosition(
            sequence=sequence,
            relative_day=relative_day,
            certainty_level=certainty,
        )

    def build_timeline(self, pericopes: Sequence[Pericope]) -> Timeline:
        events: List[TimelineEvent] = []
        for pericope in self._sort_pericopes(pericopes):
            position = self.estimate_position(pericope)
            summary = self._summarize(pericope)
            references = (
                EventReference(
                    pericope_id=pericope.pericope_id,
                    gospel_source=pericope.gospel_source,
                    timeline_position=pericope.timeline_position,
                ),
            )
            events.append(
                TimelineEvent(
                    event_id=pericope.pericope_id,
                    title=pericope.title,
                    summary=summary,
                    timeline_position=position,
                    references=references,
                )
            )
        return Timeline(events)

    def _resolve_sequence(self, pericope: Pericope) -> int:
        if pericope.timeline_position:
            return pericope.timeline_position.sequence
        return pericope.narrative_sequence

    def _sort_pericopes(self, pericopes: Iterable[Pericope]) -> List[Pericope]:
        return sorted(
            pericopes,
            key=lambda item: (
                self._resolve_sequence(item),
                item.gospel_source.value,
                item.pericope_id,
            ),
        )

    def _calculate_cluster_score(self, pericopes: Sequence[Pericope]) -> float:
        if not pericopes:
            return 0.0
        weights = [self._pericope_weight(item) for item in pericopes]
        length_avg = sum(item.verse_count for item in pericopes) / len(pericopes)
        score = sum(weights) / len(pericopes)
        score += min(length_avg * 0.01, 0.5)
        return round(score, 4)

    def _pericope_weight(self, pericope: Pericope) -> float:
        certainty = (
            pericope.timeline_position.certainty_level
            if pericope.timeline_position
            else CertaintyLevel.UNKNOWN
        )
        return self._CERTAINTY_WEIGHTS.get(certainty, 0.4)

    def _build_cluster_id(self, sequence_key: int) -> str:
        if sequence_key >= 0:
            suffix = f"{sequence_key:04d}"
        else:
            suffix = f"n{abs(sequence_key):04d}"
        return f"cluster-{suffix}"

    def _summarize(self, pericope: Pericope) -> str:
        text = pericope.text.strip()
        if not text:
            return pericope.title
        if len(text) <= self._SUMMARY_CHAR_LIMIT:
            return text
        clipped = text[: self._SUMMARY_CHAR_LIMIT].rsplit(" ", 1)[0]
        if not clipped:
            clipped = text[: self._SUMMARY_CHAR_LIMIT]
        return f"{clipped}..."
