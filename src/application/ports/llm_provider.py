from __future__ import annotations

from typing import Any, Iterable, Mapping, Protocol, runtime_checkable


@runtime_checkable
class ILLMProvider(Protocol):
    """Interface para provedores de LLM."""

    def generate(self, prompt: str, *, options: Mapping[str, Any] | None = None) -> str:
        """Gera uma única resposta para o prompt fornecido."""

    def stream(self, prompt: str, *, options: Mapping[str, Any] | None = None) -> Iterable[str]:
        """Gere fluxos parciais para o prompt fornecido."""
