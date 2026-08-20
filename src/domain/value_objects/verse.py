from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Verse:
    """
    Representa um versículo individual dentro de um capítulo bíblico,
    incluindo seu texto associado.
    """

    chapter: int
    number: int
    text: str

    def __post_init__(self) -> None:
        if self.chapter < 1:
            raise ValueError("chapter must be greater than zero")
        if self.number < 1:
            raise ValueError("verse number must be greater than zero")
        sanitized = self.text.strip()
        if not sanitized:
            raise ValueError("verse text cannot be empty")
        object.__setattr__(self, "text", sanitized)

    def to_dict(self) -> dict[str, object]:
        """Serializa o versículo em uma representação de dicionário."""
        return {
            "chapter": self.chapter,
            "number": self.number,
            "text": self.text,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "Verse":
        """Cria um versículo a partir de um dicionário."""
        return cls(
            chapter=int(data["chapter"]),
            number=int(data["number"]),
            text=str(data["text"]),
        )

    @property
    def reference(self) -> str:
        """Retorna a referência do versículo no formato "capítulo:número"."""
        return f"{self.chapter}:{self.number}"
