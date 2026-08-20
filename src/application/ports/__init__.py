"""Camada de Portas da aplicação expondo contratos de serviços externos."""

from .llm_provider import ILLMProvider
from .xml_parser import IXMLParser
from .logger import ILogger

__all__ = [
    "ILLMProvider",
    "IXMLParser",
    "ILogger",
]
