from dataclasses import dataclass
from src.domain.entities.pericope import Pericope
@dataclass(frozen=True)
class ConsolidationRequest:
    """
    DTO para solicitar a consolidação de duas perícopes que deram MATCH.
    """
    target_pericope: Pericope
    candidate_pericope: Pericope

@dataclass(frozen=True)
class ConsolidatedText:
    title: str
    text: str

@dataclass(frozen=True)
class ConsolidationResult:
    """
    DTO com o resultado da consolidação.
    """
    draft: ConsolidatedText
