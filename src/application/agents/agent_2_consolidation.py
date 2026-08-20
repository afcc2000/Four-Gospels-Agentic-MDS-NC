from __future__ import annotations

import json
from typing import Sequence

from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langfuse.langchain import CallbackHandler

from src.application.agents.base_agent import BaseAgent
from src.application.ports import ILLMProvider, ILogger
from src.domain.services import (
    IConsolidationService,
    TemporalCluster,
)
from src.application.dto.consolidation import ConsolidationRequest, ConsolidationResult, ConsolidatedText

# =================================================================================================
# TEMPLATE DE PROMPT
# =================================================================================================
_CONSOLIDATION_PROMPT = """You are an expert in harmonizing biblical texts.
Your task is to create a MAXIMALIST, ENRICHED consolidated text that merges two versions of the same event (Pericope A and Pericope B).

OBJECTIVE:
Create a single text that combines information from both sources, strictly preserving ALL unique details from each.
The resulting text should likely be LONGER than the individual inputs because it must contain every specific detail found in either source.

Pericope A (Source 1):
Title: {title_a}
Text: {text_a}

Pericope B (Source 2):
Title: {title_b}
Text: {text_b}

GUIDELINES:
1. **NO SUMMARY**: Do not summarize. Your goal is VALID consolidation.
2. **PRESERVE DETAILS**: Include EVERY unique name, place, number, specific quote, or minor action mentioned in EITHER text.
3. **HARMONIZE**: If Source A says "two men" and Source B says "Bartimaeus", write "two men, one of whom was Bartimaeus".
4. **LENGTH**: Do not worry about word count. Prioritize completeness.
5. **LANGUAGE**: The output text MUST be in ENGLISH.
6. **NEUTRALITY**: Use neutral and respectful language.

Respond exclusively in JSON with the format:
{{
    "consolidated_title": "Descriptive Harmonized Title",
    "consolidated_text": "Complete enriched text..."
}}
"""

class ConsolidationAgent(
    BaseAgent[ConsolidationRequest, ConsolidationResult]
):
    """
    Funde versões paralelas do mesmo evento em uma descrição unificada,
    preservando detalhes únicos.
    """

    def __init__(
        self,
        llm_provider: ILLMProvider,
        consolidation_service: IConsolidationService,
        logger: ILogger,
    ) -> None:
        super().__init__(llm_provider, logger)
        self._consolidation_service = consolidation_service
        
        # Configuração do Prompt
        self._prompt = PromptTemplate(
            input_variables=["title_a", "text_a", "title_b", "text_b"],
            template=_CONSOLIDATION_PROMPT,
        )
        
        # Chain: Prompt -> LLM
        self._llm_chain = self._prompt | RunnableLambda(self._call_llm)
        
        # Langfuse Callback com tag específica
        self._langfuse_handler = CallbackHandler()

    def _process(
        self,
        request: ConsolidationRequest,
    ) -> ConsolidationResult:
        """Funde clusters temporais em rascunhos de eventos consolidados."""
        
        target = request.target_pericope
        candidate = request.candidate_pericope
        
        self._logger.info(f"Consolidating: '{target.title}' + '{candidate.title}'")
        
        # Prepara inputs para o chain
        chain_inputs = {
            "title_a": target.title,
            "text_a": target.text,
            "title_b": candidate.title,
            "text_b": candidate.text
        }
        
        # Executa o LLM com rastreamento do Langfuse
        raw_response = self._llm_chain.invoke(
            chain_inputs, 
            config={
                "callbacks": [self._langfuse_handler],
                "tags": ["agent_2_consolidation", "cumulative_flow_execution"]
            }
        )
        
        # Parse da resposta
        try:
            consolidated_data = self._parse_response(str(raw_response))
        except ValueError as e:
            self._logger.error(f"Failed to parse response, using fallback (Target Text): {e}")
            consolidated_data = {
                "consolidated_title": target.title,
                "consolidated_text": target.text # Fallback seguro: usa o texto original do alvo
            }
        
        # Cria o objeto de domínio (DTO simplificado)
        draft = ConsolidatedText(
            title=consolidated_data["consolidated_title"],
            text=consolidated_data["consolidated_text"]
        )
        
        return ConsolidationResult(draft=draft)

    def _call_llm(self, prompt: str) -> str:
        return self._llm.generate(prompt)

    def _parse_response(self, response: str) -> dict:
        cleaned = response.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`\n")
            if cleaned.startswith("json"):
                cleaned = cleaned[4:]
        
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            self._logger.error(f"Failed to parse consolidation response: {e}")
            
            # Tentativa de recuperação via Regex para casos onde o JSON está malformado
            import re
            title_match = re.search(r'"consolidated_title"\s*:\s*"(.*?)"', response)
            text_match = re.search(r'"consolidated_text"\s*:\s*"(.*?)"', response, re.DOTALL)
            
            if title_match and text_match:
                return {
                    "consolidated_title": title_match.group(1),
                    "consolidated_text": text_match.group(1)
                }
            
            # Se falhar tudo, levanta erro para o _process lidar com fallback seguro
            raise ValueError(f"Could not parse valid JSON from response: {e}")

    def _validate_input(self, input_data: ConsolidationRequest) -> None:
        """Valida se os clusters fornecidos são adequados para consolidação."""
        if not input_data.target_pericope or not input_data.candidate_pericope:
            raise ValueError("Both pericopes are required for consolidation")

    def _validate_output(
        self,
        output: ConsolidationResult,
    ) -> None:
        """Valida se os rascunhos produzidos estão conformes."""
        if not output.draft.text:
            raise ValueError("Consolidated text cannot be empty")
