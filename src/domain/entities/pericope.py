from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Optional

from src.domain.value_objects.gospel_source import GospelSource
from src.domain.value_objects.scripture_reference import ScriptureRange, ScriptureReference
from src.domain.value_objects.source_metadata import SourceMetadata
from src.domain.value_objects.timeline_position import CertaintyLevel, TimelinePosition
from src.domain.value_objects.verse import Verse


@dataclass
class Pericope:
    """Aggregate root representando um segmento da escritura e seus metadados."""

    pericope_id: str
    gospel_source: GospelSource
    title: str
    scripture_range: ScriptureRange
    verses: List[Verse] = field(default_factory=list)
    narrative_sequence: int = 0
    timeline_position: Optional[TimelinePosition] = None
    metadata: Optional[SourceMetadata] = None

    def __post_init__(self) -> None:
        if not self.pericope_id:
            raise ValueError("pericope_id must not be empty")
        if not self.title:
            raise ValueError("title must not be empty")
        if self.narrative_sequence < 0:
            raise ValueError("narrative_sequence cannot be negative")
        if not self.verses:
            raise ValueError("pericope must contain at least one verse")
        self.verses = [self._ensure_verse(v) for v in self.verses]

    @staticmethod
    def _ensure_verse(verse: Verse) -> Verse:
        """Valida se o objeto fornecido é uma instância de Verse."""
        if not isinstance(verse, Verse):
            raise TypeError("verses must be instances of Verse")
        return verse

    @property
    def verse_count(self) -> int:
        """Retorna o número total de versículos no pericope."""
        return len(self.verses)

    @property
    def text(self) -> str:
        """Cancatena todos os versículos e retorna um texto."""
        return " ".join(verse.text for verse in self.verses)

    def update_timeline_position(self, new_position: TimelinePosition) -> None:
        """Atualiza a posição da linha do tempo do pericope."""
        self.timeline_position = new_position

    def to_dict(self) -> dict[str, object]:
        """Serializa a entidade em uma representação de dicionário."""
        payload: dict[str, object] = {
            "pericope_id": self.pericope_id,
            "gospel_source": self.gospel_source.value,
            "title": self.title,
            "scripture_range": self.scripture_range.to_dict(),
            "verses": [verse.to_dict() for verse in self.verses],
            "narrative_sequence": self.narrative_sequence,
        }
        if self.timeline_position:
            payload["timeline_position"] = {
                "sequence": self.timeline_position.sequence,
                "relative_day": self.timeline_position.relative_day,
                "certainty_level": self.timeline_position.certainty_level.value,
            }
        if self.metadata:
            payload["metadata"] = self.metadata.to_dict()
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "Pericope":
        """Cria uma entidade pericope a partir de um payload de dicionário."""
        scripture_range = ScriptureRange.from_dict(
            data["scripture_range"]  # type: ignore[arg-type]
        )
        verses = [
            Verse.from_dict(raw)  # type: ignore[arg-type]
            for raw in data["verses"]  # type: ignore[index]
        ]
        timeline_data = data.get("timeline_position")
        timeline_position = None
        if isinstance(timeline_data, dict):
            timeline_position = TimelinePosition(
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
        metadata = None
        metadata_raw = data.get("metadata")
        if isinstance(metadata_raw, dict):
            metadata = SourceMetadata(
                translation=str(metadata_raw["translation"]),
                book=str(metadata_raw["book"]),
                language=metadata_raw.get("language"),
                copyright=metadata_raw.get("copyright"),
            )
        return cls(
            pericope_id=str(data["pericope_id"]),
            gospel_source=GospelSource.from_string(str(data["gospel_source"])),
            title=str(data["title"]),
            scripture_range=scripture_range,
            verses=verses,
            narrative_sequence=int(data.get("narrative_sequence", 0)),
            timeline_position=timeline_position,
            metadata=metadata,
        )

    def contains_reference(self, reference: ScriptureReference) -> bool:
        """Verifica se a referência fornecida está dentro do intervalo do pericope."""
        return self.scripture_range.contains(reference)

    @classmethod
    def build_id(
        cls,
        gospel_source: GospelSource,
        start: ScriptureReference,
        end: ScriptureReference,
    ) -> str:
        """Gera um identificador determinístico para um pericope."""
        return f"{gospel_source.value}-{start.chapter}-{start.verse}-{end.chapter}-{end.verse}"

    @classmethod
    def from_verses(
        cls,
        gospel_source: GospelSource,
        title: str,
        verses: Iterable[Verse],
        narrative_sequence: int,
        metadata: Optional[SourceMetadata] = None,
    ) -> "Pericope":
        """Cria uma entidade pericope a partir de uma coleção de versículos."""
        verse_list = list(verses)
        if not verse_list:
            raise ValueError("verses iterable cannot be empty")
        start_ref = ScriptureReference(
            chapter=verse_list[0].chapter,
            verse=verse_list[0].number,
        )
        end_ref = ScriptureReference(
            chapter=verse_list[-1].chapter,
            verse=verse_list[-1].number,
        )
        return cls(
            pericope_id=cls.build_id(gospel_source, start_ref, end_ref),
            gospel_source=gospel_source,
            title=title,
            scripture_range=ScriptureRange(start=start_ref, end=end_ref),
            verses=verse_list,
            narrative_sequence=narrative_sequence,
            metadata=metadata,
        )
