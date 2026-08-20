from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class ScriptureReference:
    """
    Representa uma localização precisa dentro de um livro,
    identificada por capítulo e versículo.
    """

    chapter: int
    verse: int

    def __post_init__(self) -> None:
        if self.chapter < 1:
            raise ValueError("chapter must be greater than zero")
        if self.verse < 1:
            raise ValueError("verse must be greater than zero")

    def __str__(self) -> str:
        return f"{self.chapter}:{self.verse}"

    @classmethod
    def from_string(cls, reference: str) -> "ScriptureReference":
        """Parse a reference formatted as "chapter:verse"."""
        chapter_str, verse_str = reference.split(":", maxsplit=1)
        return cls(chapter=int(chapter_str), verse=int(verse_str))


@dataclass(frozen=True)
class ScriptureRange:
    """
    Representa um intervalo de referências bíblicas,
    definido por uma referência inicial e final.
    """

    start: ScriptureReference
    end: ScriptureReference

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError("end reference must be greater than or equal to start")

    @property
    def chapters(self) -> tuple[int, int]:
        """Return the start and end chapters for convenient access."""
        return (self.start.chapter, self.end.chapter)

    def contains(self, reference: ScriptureReference) -> bool:
        """Check if the supplied reference falls within this range."""
        return self.start <= reference <= self.end

    def to_dict(self) -> dict[str, str]:
        """Serialize the range to a dictionary representation."""
        return {"start": str(self.start), "end": str(self.end)}

    @classmethod
    def from_dict(cls, data: dict[str, str]) -> "ScriptureRange":
        """Create a range from its dictionary form."""
        return cls(
            start=ScriptureReference.from_string(data["start"]),
            end=ScriptureReference.from_string(data["end"]),
        )
