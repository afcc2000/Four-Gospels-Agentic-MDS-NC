"""Agentes especializados da pipeline de consolidação narrativa.

A numeração dos arquivos preserva o histórico do projeto; o mapeamento para a
numeração usada no artigo é:

    Agente 1 (Ancoragem)     -> agent_1_anchoring.TemporalAnchoringAgent
    Agente 2 (Consolidação)  -> agent_2_consolidation.ConsolidationAgent
    Agente 3 (Organizador)   -> agent_4_simple.SimpleOrganizerAgent
    Agente 4 (Fluência)      -> agent_5_fluency.FluencyAgent

Os agentes não são reexportados aqui: ``agent_1_anchoring`` depende de
``comparison_methods`` (em ``experiments/``), que só entra no ``sys.path``
quando ``run_pipeline.py`` é executado como script. Importe cada agente pelo
seu módulo.
"""

from .base_agent import BaseAgent

__all__ = ["BaseAgent"]
