from __future__ import annotations

from enum import Enum


class GospelSource(str, Enum):
    """Enumeração das fontes evangélicas suportadas."""

    MATTHEW = "matthew"
    MARK = "mark"
    LUKE = "luke"
    JOHN = "john"

    @classmethod
    def from_string(cls, value: str) -> "GospelSource":
        """Cria uma instância a partir de uma string"""
        normalized = value.strip().lower()
        for member in cls:
            if member.value == normalized or member.name.lower() == normalized:
                return member
        raise ValueError(f"Unsupported gospel source: {value}")
