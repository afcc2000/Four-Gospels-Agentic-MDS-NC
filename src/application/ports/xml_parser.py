from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Protocol, runtime_checkable

from src.domain.entities.pericope import Pericope


@runtime_checkable
class IXMLParser(Protocol):
    """Interface para provedores de análise de arquivos XML."""

    def parse(self, file_path: Path | str) -> List[Pericope]:
        """Converte um único arquivo retornando os perícopes descobertos."""

    def parse_many(self, file_paths: Sequence[Path | str]) -> List[Pericope]:
        """Converte múltiplos arquivos agregando seus perícopes."""

    def parse_directory(self, directory: Path | str) -> List[Pericope]:
        """Converte todos os arquivos XML encontrados em uma árvore de diretórios."""
