from __future__ import annotations

# =================================================================================================
# IMPORTS
# =================================================================================================

# Bibliotecas padrão do Python
import json  # Manipulação de JSON para processar a saída estruturada do LLM
import sys   # Funcionalidades do sistema (não utilizado diretamente, mas mantido por padrão)
import os    # Acesso a variáveis de ambiente e sistema de arquivos
from typing import Optional, Tuple, List # Tipagem para melhor clareza e verificação estática
from dataclasses import dataclass, field # Decoradores para criar classes de dados (DTOs) de forma concisa

# Framework LangChain (Orquestração de LLMs)
from langchain_core.prompts import PromptTemplate # Criação de templates de prompt com variáveis
from langchain_core.runnables import RunnableLambda # Encapsulamento de funções como componentes executáveis em chains

# Observabilidade (Langfuse)
from langfuse.langchain import CallbackHandler # Integração para rastreamento de execuções (traces) no Langfuse

# Classes Base e Interfaces da Aplicação
from src.application.agents.base_agent import BaseAgent # Classe base abstrata para todos os agentes
from src.application.dto.temporal_anchoring import TemporalAnchoringRequest # DTO de entrada para este agente
from src.application.ports import ILLMProvider, ILogger # Interfaces para injeção de dependência (LLM e Logger)

# Entidades e Serviços de Domínio
from src.domain.services import (
    ITemporalAnchoringService, # Interface do serviço de domínio (lógica de negócio pura)
    TemporalAnchoringResult,   # Objeto de resultado deste agente
    AnchoringDecision,         # Enum para a decisão (MATCH ou NEW_EVENT)
    TemporalCluster            # Entidade que representa um agrupamento de perícopes (mesmo evento)
)
from src.domain.entities.pericope import Pericope # Entidade principal que representa um trecho bíblico

# Métodos de Comparação (Embeddings)
from comparison_methods.gemma_local_embedder import calcular_similaridade_gemma_local # Função para cálculo de similaridade semântica local


# =================================================================================================
# TEMPLATE DE PROMPT
# =================================================================================================
# Define a instrução que será enviada ao LLM.
# Ele instrui o modelo a atuar como um especialista, comparar dois textos e retornar um JSON.
# As chaves {variavel} serão substituídas pelos dados reais no método _run_llm_decision.
_PROMPT_TEMPLATE = """You are an expert in Gospel textual analysis.
Your task is to compare two pericopes (biblical passages) and determine if they describe the SAME historical/narrative EVENT or if they are DISTINCT events.

Pericope A (Candidate):
Title: {candidate_title}
Text: {candidate_text}

Pericope B (Target):
Title: {target_title}
Text: {target_text}

Calculated Semantic Similarity: {similarity_score:.4f}

Analyze the following criteria:
1. **Core Action**: Is the MAIN event the same? (e.g., healing a leper, calling a disciple, a specific parable).
2. **Key Figures**: Are the main characters the same?
3. **Flexible Details**: Be PERMISSIVE with differences in location, time, or specific wording. Synoptic Gospels often vary in these details.

**CRITICAL INSTRUCTION**:
- If the CORE historical event is the same, you MUST output "MATCH".
- Do NOT output "NEW_EVENT" just because of minor differences in details (e.g., "on a mountain" vs "on a plain").
- The goal is to GROUP parallel accounts so they can be harmonized later.
- Only output "NEW_EVENT" if the events are clearly distinct in nature or time.

Respond exclusively in JSON with the format:
{{
    "decision": "MATCH" or "NEW_EVENT",
    "confidence": <float between 0.0 and 1.0>,
    "justification": "brief explanation of why"
}}
"""

_TITLE_ONLY_PROMPT_TEMPLATE = """You are an expert in Gospel textual analysis.
Your task is to compare two pericope TITLES and determine if they describe the SAME historical/narrative EVENT.

Pericope A (Candidate):
Title: {candidate_title}

Pericope B (Target):
Title: {target_title}

Calculated Semantic Similarity: {similarity_score:.4f}

Analyze if the titles clearly refer to the same event.

Respond exclusively in JSON with the format:
{{
    "decision": "MATCH" or "NEW_EVENT",
    "confidence": <float between 0.0 and 1.0>,
    "justification": "brief explanation of why"
}}
"""

# =================================================================================================
# CLASSES AUXILIARES
# =================================================================================================
@dataclass(frozen=True)
class _LLMDecision:
    """
    Classe interna para tipar o retorno estruturado do LLM.
    Facilita o manuseio da resposta (decision, confidence, justification) no código.
    """
    decision: AnchoringDecision
    confidence: float
    justification: str

@dataclass
class TemporalAnchoringConfig:
    """
    Configuração para experimentos de otimização do Agente 1.
    """
    # 0.60 e o valor da execucao publicada, definido empiricamente para reduzir
    # falsos negativos. run_pipeline.py o passa explicitamente; este default
    # existe para que instanciar o agente sem `config` reproduza o artigo.
    similarity_threshold: float = 0.60
    use_title_only: bool = False
    use_combined_score: bool = False



# =================================================================================================
# CLASSE PRINCIPAL DO AGENTE
# =================================================================================================
class TemporalAnchoringAgent(BaseAgent[TemporalAnchoringRequest, TemporalAnchoringResult]):
    """
    Agente responsável pela Ancoragem Temporal (Agent 1).
    
    Objetivo:
    Receber uma perícope de um novo Evangelho (ex: Lucas) e tentar "ancorá-la"
    no resumo candidato (ex: Mateus).
    
    Processo:
    1. Recebe a perícope alvo e a lista de perícopes candidatas.
    2. Usa Embeddings (Gemma) para encontrar o candidato mais similar.
    3. Se a similaridade for alta, usa um LLM para confirmar se é o mesmo evento.
    4. Retorna MATCH (com cluster) ou NEW_EVENT.
    """



    def __init__(
        self,
        llm_provider: ILLMProvider,
        anchoring_service: ITemporalAnchoringService,
        logger: ILogger,
        config: Optional[TemporalAnchoringConfig] = None
    ) -> None:
        """
        Inicializa o agente com suas dependências.
        
        Args:
            llm_provider: O serviço que conecta com a API de IA (OpenAI, etc).
            anchoring_service: Serviço de domínio para lógica temporal (injetado mas usado indiretamente aqui).
            logger: Sistema de logs para rastreabilidade.
            config: Configuração opcional para experimentos.
        """
        super().__init__(llm_provider, logger)
        self._anchoring_service = anchoring_service
        self._config = config or TemporalAnchoringConfig()
        
        # Configura o Template do Prompt com as variáveis esperadas.
        if self._config.use_title_only:
            self._prompt = PromptTemplate(
                input_variables=[
                    "candidate_title",
                    "target_title",
                    "similarity_score"
                ],
                template=_TITLE_ONLY_PROMPT_TEMPLATE,
            )
        else:
            self._prompt = PromptTemplate(
                input_variables=[
                    "candidate_title",
                    "candidate_text",
                    "target_title",
                    "target_text",
                    "similarity_score"
                ],
                template=_PROMPT_TEMPLATE,
            )
        
        # Cria a "Chain" (Cadeia) de execução do LangChain.
        # O operador '|' (pipe) conecta o Prompt ao RunnableLambda.
        # Fluxo: Entradas -> Prompt Formatado -> Função _call_llm -> Texto de Saída.
        self._llm_chain = self._prompt | RunnableLambda(self._call_llm)

        # Initialize Langfuse CallbackHandler
        # We rely on environment variables (LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST)
        # which are loaded via dotenv in the entry point.
        self._langfuse_handler = CallbackHandler()

    def _process(
        self,
        payload: TemporalAnchoringRequest,
    ) -> TemporalAnchoringResult:
        """
        Método principal de execução do agente (chamado pelo método 'execute' da classe pai).
        
        Este método implementa o fluxo de trabalho "RAG-like" (Retrieval-Augmented Generation)
        para ancoragem temporal:
        1. Recuperação (Retrieval): Busca o candidato mais similar usando embeddings (rápido).
        2. Geração/Decisão (Generation): Usa o LLM para analisar profundamente o melhor candidato (preciso).
        
        Args:
            payload: O objeto contendo a perícope alvo e a lista de candidatos (resumo).
            
        Returns:
            TemporalAnchoringResult: O resultado contendo a decisão (MATCH/NEW_EVENT) e, se houver match, o cluster.
        """
        
        target_pericope = payload.pericope
        candidate_summary = payload.candidate_summary
        
        self._logger.info(f"Processing pericope: {target_pericope.pericope_id} - {target_pericope.title}")

        best_match_score = 0.0
        best_match_pericope = None

        # -------------------------------------------------------------------------
        # PASSO 1: Filtragem/Busca com Embeddings (Gemma Local)
        # -------------------------------------------------------------------------
        # O objetivo aqui é reduzir o espaço de busca. Comparar a perícope alvo com TODAS
        # as candidatas usando LLM seria muito lento e caro.
        # Usamos embeddings (representações vetoriais) para encontrar a similaridade semântica.
        
        for candidate_pericope in candidate_summary:
            text1 = target_pericope.text
            text2 = candidate_pericope.text
            
            # Validação básica para evitar erros com textos vazios
            if not text1 or not text2:
                continue

            # Calcula a pontuação de similaridade (0.0 a 1.0)
            # A lógica varia conforme a configuração (apenas título, combinado ou apenas texto)
            if self._config.use_title_only:
                score = calcular_similaridade_gemma_local(target_pericope.title, candidate_pericope.title)
            elif self._config.use_combined_score:
                # Média entre similaridade de texto e título para balancear precisão
                score_text = calcular_similaridade_gemma_local(text1, text2)
                score_title = calcular_similaridade_gemma_local(target_pericope.title, candidate_pericope.title)
                if score_text is not None and score_title is not None:
                    score = (score_text + score_title) / 2.0
                else:
                    score = score_text if score_text is not None else score_title
            else:
                # Padrão: compara o texto completo das perícopes
                score = calcular_similaridade_gemma_local(text1, text2)
            
            # Atualiza o "vencedor" (melhor candidato) se a pontuação for maior
            if score is not None and score > best_match_score:
                best_match_score = score
                best_match_pericope = candidate_pericope

        self._logger.info(f"Best embedding match score: {best_match_score}")

        # -------------------------------------------------------------------------
        # PASSO 2: Decisão Refinada com LLM
        # -------------------------------------------------------------------------
        # Apenas se o melhor candidato tiver uma similaridade mínima (threshold),
        # acionamos o LLM para uma verificação profunda.
        # Isso economiza tokens e tempo, evitando enviar pares nada a ver para o LLM.
        
        if best_match_score >= self._config.similarity_threshold and best_match_pericope:
            # Chama o método que monta o prompt e invoca o LLM
            llm_decision = self._run_llm_decision(
                target_pericope,
                best_match_pericope,
                best_match_score
            )
            
            # Se o LLM decidir que é o MESMO evento (MATCH):
            if llm_decision.decision == AnchoringDecision.MATCH:
                # Cria um objeto TemporalCluster representando a união desses eventos
                cluster = TemporalCluster(
                    cluster_id=f"cluster_{target_pericope.pericope_id}_{best_match_pericope.pericope_id}",
                    pericopes=(best_match_pericope, target_pericope),
                    representative_score=llm_decision.confidence
                )
                # Retorna o resultado confirmando o MATCH
                return TemporalAnchoringResult(
                    decision=AnchoringDecision.MATCH,
                    pericope=target_pericope,
                    cluster=cluster,
                    candidate=best_match_pericope
                )
        
        # -------------------------------------------------------------------------
        # PASSO 3: Fallback (Novo Evento)
        # -------------------------------------------------------------------------
        # Se chegamos aqui, significa que:
        # a) Nenhuma perícope candidata atingiu o threshold de similaridade.
        # b) OU atingiu, mas o LLM analisou e disse que são eventos diferentes (NEW_EVENT).
        # Portanto, classificamos a perícope alvo como um NOVO EVENTO.
        
        return TemporalAnchoringResult(
            decision=AnchoringDecision.NEW_EVENT,
            pericope=target_pericope,
            cluster=None,
            candidate=best_match_pericope
        )

    def _call_llm(self, prompt: str) -> str:
        """
        Função wrapper para chamar o provedor de LLM.
        É usada dentro do RunnableLambda da chain.
        """
        return self._llm.generate(prompt)

    def _run_llm_decision(
        self,
        target: Pericope,
        candidate: Pericope,
        score: float
    ) -> _LLMDecision:
        """
        Orquestra a chamada ao LLM: prepara inputs, invoca a chain e faz parse da resposta.
        
        Esta função é responsável por:
        1. Preparar as variáveis que serão injetadas no PromptTemplate.
        2. Invocar a chain do LangChain (Prompt + LLM).
        3. Receber a resposta bruta (string).
        4. Chamar o parser para converter em objeto estruturado.
        """
        # Prepara o dicionário de variáveis para o PromptTemplate
        chain_inputs = {
            "candidate_title": candidate.title,
            "target_title": target.title,
            "similarity_score": score
        }

        # Adiciona os textos completos (ou truncados) se não estivermos no modo "apenas título"
        if not self._config.use_title_only:
            chain_inputs["candidate_text"] = self._prepare_excerpt(candidate.text)
            chain_inputs["target_text"] = self._prepare_excerpt(target.text)

        # Formata o prompt (apenas para log/debug, não é enviado ao LLM aqui, a chain faz isso)
        prompt_text = self._prompt.format(**chain_inputs)

        # Tenta uma vez e, se o parse falhar, tenta novamente antes de desistir.
        # Isso evita que um hiccup pontual de formatação do LLM decida o resultado.
        for attempt in range(1, 3):
            # Executa a chain (Prompt -> LLM)
            # Passamos o callback do Langfuse para rastrear a execução (custo, latência, trace)
            raw_response = self._llm_chain.invoke(
                chain_inputs,
                config={
                    "callbacks": [self._langfuse_handler],
                    "tags": ["agent_1_anchoring", "cumulative_flow_execution"]
                }
            )

            # Normaliza a resposta para string (caso venha como dict ou outro tipo)
            if isinstance(raw_response, dict):
                response_text = str(raw_response.get("text", ""))
            else:
                response_text = str(raw_response)

            # Loga a resposta bruta para fins de debug e auditoria
            self._logger.debug(
                "anchoring.llm_response",
                target_id=target.pericope_id,
                candidate_id=candidate.pericope_id,
                attempt=attempt,
                response=response_text
            )

            decision = self._parse_llm_response(response_text)
            if decision is not None:
                return decision

            self._logger.warning(
                "anchoring.llm_response_unparseable",
                target_id=target.pericope_id,
                candidate_id=candidate.pericope_id,
                attempt=attempt
            )

        # Duas tentativas falharam em produzir JSON válido: assume NEW_EVENT por segurança,
        # mas de forma auditável (o warning acima registra as duas tentativas com os IDs envolvidos).
        return _LLMDecision(
            decision=AnchoringDecision.NEW_EVENT,
            confidence=0.0,
            justification="Parse error after retry"
        )

    def _parse_llm_response(self, response: str) -> Optional[_LLMDecision]:
        """
        Analisa a string retornada pelo LLM e converte para um objeto estruturado.

        Retorna None (em vez de um valor default) quando não é possível extrair um
        JSON válido, para que o chamador decida se tenta novamente ou desiste.
        """
        payload = self._extract_json_payload(response)
        if payload is None:
            return None

        # Extrai os campos com valores default seguros
        decision_str = str(payload.get("decision", "NEW_EVENT")).upper()

        # Mapeia string para o Enum AnchoringDecision
        decision = AnchoringDecision.MATCH if decision_str == "MATCH" else AnchoringDecision.NEW_EVENT

        try:
            confidence = float(payload.get("confidence", 0.5))
        except (TypeError, ValueError):
            confidence = 0.5

        justification = str(payload.get("justification", ""))

        return _LLMDecision(
            decision=decision,
            confidence=confidence,
            justification=justification
        )

    @staticmethod
    def _extract_json_payload(response: str) -> Optional[dict]:
        """
        Extrai o primeiro objeto JSON válido de uma resposta de LLM.

        Tenta primeiro um parse direto (após remover cercas de código Markdown).
        Se falhar — por exemplo, quando o modelo intercala texto antes/depois do
        JSON — varre a resposta em busca do primeiro bloco "{...}" com chaves
        balanceadas e tenta parsear apenas esse trecho.
        """
        cleaned = response.strip()

        # Remove formatação de markdown (```json ... ```) se presente
        # Isso é comum em modelos de chat que formatam a saída.
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`\n")
            if cleaned.startswith("json"):
                cleaned = cleaned[4:]

        try:
            return json.loads(cleaned)
        except Exception:
            pass

        # Fallback: procura o primeiro objeto JSON com chaves balanceadas dentro do texto,
        # cobrindo o caso de o LLM ter incluído prosa antes/depois do bloco JSON.
        start = response.find("{")
        while start != -1:
            depth = 0
            for i in range(start, len(response)):
                char = response[i]
                if char == "{":
                    depth += 1
                elif char == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = response[start:i + 1]
                        try:
                            return json.loads(candidate)
                        except Exception:
                            break
            start = response.find("{", start + 1)

        return None

    def _prepare_excerpt(self, text: str, *, limit: int = 1000) -> str:
        """
        Trunca o texto para evitar estourar o limite de tokens do prompt.
        
        Args:
            text: O texto original.
            limit: O número máximo de caracteres permitidos.
            
        Returns:
            str: O texto normalizado e truncado.
        """
        # Remove espaços excessivos e quebras de linha para economizar tokens
        normalized = " ".join(text.split())
        
        if len(normalized) <= limit:
            return normalized
            
        # Adiciona reticências para indicar corte
        return normalized[:limit] + "..."

    def _validate_input(self, input_data: TemporalAnchoringRequest) -> None:
        """
        Valida se os dados de entrada estão corretos antes do processamento.
        Garante que não estamos processando dados nulos ou incompletos.
        """
        if not input_data.pericope:
            raise ValueError("Input pericope is missing")
        if input_data.candidate_summary is None:
             raise ValueError("Candidate summary is missing")

    def _validate_output(self, output: TemporalAnchoringResult) -> None:
        """
        Valida se o resultado gerado faz sentido lógico (Invariantes de Domínio).
        
        Regras:
        1. Se for MATCH, DEVE haver um cluster associado.
        2. Se for NEW_EVENT, NÃO deve haver cluster.
        """
        if output.decision == AnchoringDecision.MATCH and not output.cluster:
            raise ValueError("Match decision requires a cluster")
        if output.decision == AnchoringDecision.NEW_EVENT and output.cluster:
            raise ValueError("New event decision should not have a cluster")
