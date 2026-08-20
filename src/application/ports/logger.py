from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class ILogger(Protocol):
    """Interface para logging estruturado com contexto arbitrário."""

    def debug(self, event: str, **context: object) -> None:
        """Log debug messages with arbitrary context."""

    def info(self, event: str, **context: object) -> None:
        """Log informational messages with arbitrary context."""

    def warning(self, event: str, **context: object) -> None:
        """Log warning messages with arbitrary context."""

    def error(self, event: str, **context: object) -> None:
        """Log error information with arbitrary context."""
