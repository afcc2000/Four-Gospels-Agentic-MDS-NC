from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class SourceMetadata:
    """Metadata sobre o documento fonte usado para construir uma perícopa."""

    translation: str
    book: str
    language: Optional[str] = None
    copyright: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.translation:
            raise ValueError("translation cannot be empty")
        if not self.book:
            raise ValueError("book cannot be empty")

    def to_dict(self) -> dict[str, Optional[str]]:
        """Serializa os metadados em uma representação de dicionário."""
        return {
            "translation": self.translation,
            "book": self.book,
            "language": self.language,
            "copyright": self.copyright,
        }
