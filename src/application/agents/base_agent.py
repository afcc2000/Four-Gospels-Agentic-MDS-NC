from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from src.application.ports import ILLMProvider, ILogger

TInput = TypeVar("TInput")
TOutput = TypeVar("TOutput")


class BaseAgent(ABC, Generic[TInput, TOutput]):
	"""Prove um fluxo de execução consistente para agentes especializados."""

	def __init__(self, llm_provider: ILLMProvider, logger: ILogger) -> None:
		self._llm = llm_provider
		self._logger = logger

	def execute(self, input_data: TInput) -> TOutput:
		"""Executa o agente com o payload de entrada fornecido."""
		self._logger.info("agent.start", agent=self.__class__.__name__)
		self._validate_input(input_data)
		result = self._process(input_data)
		self._validate_output(result)
		self._logger.info("agent.end", agent=self.__class__.__name__)
		return result

	@abstractmethod
	def _process(self, input_data: TInput) -> TOutput:
		"""Método para implementar a lógica executada pelo agente."""

	def _validate_input(self, input_data: TInput) -> None:
		"""Valida o payload de entrada antes do processamento."""
		if input_data is None:
			raise ValueError("input_data must not be None")

	def _validate_output(self, output: TOutput) -> None:
		"""Valida o payload de saída após o processamento."""
		if output is None:
			raise ValueError("output must not be None")

