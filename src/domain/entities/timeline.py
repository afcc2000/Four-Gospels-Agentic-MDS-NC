"""Timeline aggregate organizing consolidated events chronologically."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple

from src.domain.value_objects.event_reference import EventReference
from src.domain.value_objects.timeline_position import CertaintyLevel, TimelinePosition


@dataclass(frozen=True)
class TimelineEvent:
    """Value object representa um evento na linha do tempo."""

    event_id: str
    title: str
    summary: str
    timeline_position: TimelinePosition
    references: Tuple[EventReference, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.event_id:
            raise ValueError("event_id cannot be empty")
        if not self.title:
            raise ValueError("title cannot be empty")
        if not self.summary:
            raise ValueError("summary cannot be empty")
        refs = tuple(self.references)
        for ref in refs:
            if not isinstance(ref, EventReference):
                raise TypeError("references must be instances of EventReference")
        object.__setattr__(self, "references", refs)


class Timeline:
    """Aggregate que organiza eventos cronologicamente."""

    def __init__(self, events: Optional[Iterable[TimelineEvent]] = None) -> None:
        self._events: List[TimelineEvent] = []
        if events:
            for event in events:
                self.add_event(event)

    def __iter__(self) -> Iterator[TimelineEvent]:
        return iter(self._events)

    @property
    def events(self) -> Tuple[TimelineEvent, ...]:
        """Retorna uma tupla imutável de eventos na linha do tempo."""
        return tuple(self._events)

    def add_event(self, event: TimelineEvent) -> None:
        """Insere um evento preservando a ordem cronológica e a unicidade."""
        if self.contains(event.event_id):
            raise ValueError(f"event with id '{event.event_id}' already exists")
        index = self.find_position_for(event.timeline_position)
        self._events.insert(index, event)

    def update_event(self, event: TimelineEvent) -> None:
        """Atualiza um evento existente na linha do tempo."""
        for idx, current in enumerate(self._events):
            if current.event_id == event.event_id:
                del self._events[idx]
                index = self.find_position_for(event.timeline_position)
                self._events.insert(index, event)
                return
        raise KeyError(f"event with id '{event.event_id}' not found")

    def remove_event(self, event_id: str) -> None:
        """Remove um evento por identificador."""
        for idx, current in enumerate(self._events):
            if current.event_id == event_id:
                del self._events[idx]
                return
        raise KeyError(f"event with id '{event_id}' not found")

    def contains(self, event_id: str) -> bool:
        """Verifica se um evento com o identificador existe na linha do tempo."""
        return any(event.event_id == event_id for event in self._events)

    def get_event(self, event_id: str) -> TimelineEvent:
        """Recupera um evento por seu identificador."""
        for event in self._events:
            if event.event_id == event_id:
                return event
        raise KeyError(f"event with id '{event_id}' not found")

    def find_position_for(self, position: TimelinePosition) -> int:
        """
        Encontra o índice apropriado para inserir um evento
        baseado em sua posição na linha do tempo.
        """
        for index, event in enumerate(self._events):
            if position <= event.timeline_position:
                return index
        return len(self._events)

    def calculate_kendall_tau(self, reference_order: Sequence[str]) -> float:
        """
        Calcula uma aproximação do Kendall Taus comparando com uma ordenação de referência.
        """
        order_map = {event_id: idx for idx, event_id in enumerate(reference_order)}
        filtered_ids = [
            event.event_id
            for event in self._events
            if event.event_id in order_map
        ]
        n = len(filtered_ids)
        if n < 2:
            return 0.0
        concordant = 0
        discordant = 0
        for i in range(n - 1):
            for j in range(i + 1, n):
                first = order_map[filtered_ids[i]]
                second = order_map[filtered_ids[j]]
                if first < second:
                    concordant += 1
                elif first > second:
                    discordant += 1
        total_pairs = concordant + discordant
        if total_pairs == 0:
            return 0.0
        return (concordant - discordant) / total_pairs

    def to_dict(self) -> dict[str, list[dict[str, object]]]:
        """Serializa a linha do tempo em um dicionário."""
        return {
            "events": [
                {
                    "event_id": event.event_id,
                    "title": event.title,
                    "summary": event.summary,
                    "timeline_position": {
                        "sequence": event.timeline_position.sequence,
                        "relative_day": event.timeline_position.relative_day,
                        "certainty_level": event.timeline_position.certainty_level.value,
                    },
                    "references": [
                        {
                            "pericope_id": ref.pericope_id,
                            "gospel_source": ref.gospel_source.value
                            if hasattr(ref.gospel_source, "value")
                            else str(ref.gospel_source),
                            "timeline_position": (
                                None
                                if ref.timeline_position is None
                                else {
                                    "sequence": ref.timeline_position.sequence,
                                    "relative_day": ref.timeline_position.relative_day,
                                    "certainty_level": ref.timeline_position.certainty_level.value,
                                }
                            ),
                        }
                        for ref in event.references
                    ],
                }
                for event in self._events
            ]
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "Timeline":
        """Cria uma linha do tempo a partir de um dicionário serializado."""
        events_payload = data.get("events", [])
        events: List[TimelineEvent] = []
        for raw_event in events_payload:  # type: ignore[assignment]
            timeline_data = raw_event["timeline_position"]  # type: ignore[index]
            position = TimelinePosition(
                sequence=int(timeline_data["sequence"]),
                relative_day=(
                    None
                    if timeline_data.get("relative_day") is None
                    else int(timeline_data["relative_day"])
                ),
                certainty_level=CertaintyLevel(
                    str(
                        timeline_data.get(
                            "certainty_level", CertaintyLevel.UNKNOWN.value
                        )
                    ).lower()
                ),
            )
            references_payload = raw_event.get("references", [])  # type: ignore[index]
            references = []
            for ref in references_payload:
                ref_position_data = ref.get("timeline_position")
                ref_position = None
                if isinstance(ref_position_data, dict):
                    ref_position = TimelinePosition(
                        sequence=int(ref_position_data["sequence"]),
                        relative_day=(
                            None
                            if ref_position_data.get("relative_day") is None
                            else int(ref_position_data["relative_day"])
                        ),
                        certainty_level=CertaintyLevel(
                            str(
                                ref_position_data.get(
                                    "certainty_level",
                                    CertaintyLevel.UNKNOWN.value,
                                )
                            ).lower()
                        ),
                    )
                references.append(
                    EventReference(
                        pericope_id=str(ref["pericope_id"]),
                        gospel_source=str(ref["gospel_source"]),
                        timeline_position=ref_position,
                    )
                )
            events.append(
                TimelineEvent(
                    event_id=str(raw_event["event_id"]),
                    title=str(raw_event["title"]),
                    summary=str(raw_event["summary"]),
                    timeline_position=position,
                    references=tuple(references),
                )
            )
        return cls(events=events)
