import sys
import os
import json
from pathlib import Path
from typing import TypedDict, List, Dict, Any, Annotated, Set, Mapping
import operator
from dotenv import load_dotenv

load_dotenv()

# =================================================================================================
# CONFIGURAÇÃO DE PATH
# =================================================================================================
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, "..", "..", ".."))
if root_dir not in sys.path:
    sys.path.append(root_dir)

# Add experiments folder to path to allow importing comparison_methods
experiments_dir = os.path.join(root_dir, "experiments")
if experiments_dir not in sys.path:
    sys.path.append(experiments_dir)

# =================================================================================================
# IMPORTAÇÕES DO PROJETO
# =================================================================================================
from src.application.agents.agent_1_anchoring import TemporalAnchoringAgent, TemporalAnchoringConfig
from src.application.agents.agent_2_consolidation import ConsolidationAgent
from src.application.agents.agent_4_simple import SimpleOrganizerAgent
from src.application.agents.agent_5_fluency import FluencyAgent
from src.application.dto.temporal_anchoring import TemporalAnchoringRequest
from src.application.dto.consolidation import ConsolidationRequest
from src.application.ports import ILLMProvider, ILogger
from src.infrastructure.adapters.xml.xml_parser_adapter import XMLParserAdapter
from src.infrastructure.services.temporal_anchoring_service import TemporalAnchoringService
from src.domain.value_objects.gospel_source import GospelSource
from src.domain.services.types import AnchoringDecision
from src.domain.entities.pericope import Pericope
from src.domain.services import IConsolidationService, ConsolidatedEventDraft, TemporalCluster

# =================================================================================================
# IMPORTAÇÕES LANGGRAPH
# =================================================================================================
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

# =================================================================================================
# MOCKS / IMPLEMENTAÇÕES DUMMY
# =================================================================================================
from langchain_openai import ChatOpenAI

class OpenAILLMProvider(ILLMProvider):
    def __init__(self, api_key: str, model: str = "gpt-4o"):
        self._llm = ChatOpenAI(api_key=api_key, model=model, temperature=0.0)

    def generate(self, prompt: str, *, options: Mapping[str, Any] | None = None) -> str:
        # LangChain's invoke() takes callbacks/tags via the `config` RunnableConfig,
        # not as top-level kwargs (it forwards config's callbacks itself, so passing
        # callbacks as a kwarg too raises "multiple values for keyword argument").
        response = self._llm.invoke(prompt, config=options or {})
        return str(response.content)
    
    def generate_json(self, prompt: str, schema: dict) -> dict:
        return {}

class ConsoleLogger(ILogger):
    def info(self, message: str, **kwargs):
        print(f"[INFO] {message} {kwargs}")
    
    def error(self, message: str, **kwargs):
        print(f"[ERROR] {message} {kwargs}")
    
    def warning(self, message: str, **kwargs):
        print(f"[WARN] {message} {kwargs}")
    
    def debug(self, message: str, **kwargs):
        pass

class DummyConsolidationService(IConsolidationService):
    def extract_unique_details(self, cluster: TemporalCluster) -> Any:
        return {}

    def consolidate_cluster(self, cluster: TemporalCluster) -> ConsolidatedEventDraft:
        raise NotImplementedError("Not used in this agent implementation")

    def consolidate(self, clusters: Any) -> Any:
        raise NotImplementedError("Not used in this agent implementation")

# =================================================================================================
# ESTADO DO GRAFO (BATCH STATE)
# =================================================================================================
class BatchState(TypedDict):
    target_pericopes: List[Pericope]
    references: Dict[str, List[Pericope]]  # Key: GospelSource value (e.g., "MATTHEW")
    current_index: int
    results: Annotated[List[Dict[str, Any]], operator.add] # Append-only list
    new_events_buffer: Annotated[List[Dict[str, Any]], operator.add] # Append-only list
    final_timeline: List[Dict[str, Any]] # Final organized list
    fluent_narrative: str
    fluency_metadata: Dict[str, Any]
    processed_candidate_ids: Set[str] # Key: "{source}::{pericope_id}"


# =================================================================================================
# NÓS DO GRAFO
# =================================================================================================

def init_data(state: BatchState) -> BatchState:
    """Carrega os dados XML se ainda não estiverem no estado."""
    print("--- Initializing Data ---")
    
    if state.get("target_pericopes") and state.get("references"):
        return state

    data_dir = Path(root_dir) / "data" / "raw"
    parser = XMLParserAdapter()
    
    # Carrega Mateus (Target)
    matthew_path = data_dir / "NIV_Matthew_PW_with_pericopes.xml"
    target_pericopes = parser.parse(matthew_path)
    print(f"Loaded {len(target_pericopes)} pericopes from Matthew (Target).")

    # Carrega Referências (Lucas, Marcos, João)
    references = {}
    
    luke_path = data_dir / "NIV_Luke_PW_with_pericopes.xml"
    if luke_path.exists():
        references[GospelSource.LUKE.value] = parser.parse(luke_path)
        print(f"Loaded {len(references[GospelSource.LUKE.value])} pericopes from Luke.")
        
    mark_path = data_dir / "NIV_Mark_PW_with_pericopes.xml"
    if mark_path.exists():
        references[GospelSource.MARK.value] = parser.parse(mark_path)
        print(f"Loaded {len(references[GospelSource.MARK.value])} pericopes from Mark.")
        
    john_path = data_dir / "NIV_John_PW_with_pericopes.xml"
    if john_path.exists():
        references[GospelSource.JOHN.value] = parser.parse(john_path)
        print(f"Loaded {len(references[GospelSource.JOHN.value])} pericopes from John.")

    return {
        "target_pericopes": target_pericopes,
        "references": references,
        "current_index": 0,
        "results": [],
        "new_events_buffer": [],
        "final_timeline": [],
        "final_timeline": [],
        "fluent_narrative": "",
        "fluency_metadata": {},
        "processed_candidate_ids": set()
    }

from src.domain.value_objects.verse import Verse


def process_pericope(state: BatchState) -> BatchState:
    """Processa uma única perícope de Mathew contra todas as referências (Cumulativo)."""
    idx = state["current_index"]
    target_pericopes = state["target_pericopes"]
    
    if idx >= len(target_pericopes):
        return state
        
    original_target_p = target_pericopes[idx]
    print(f"\n--- Processing Matthew Pericope {idx+1}/{len(target_pericopes)}: {original_target_p.title} ---")
    
    # Setup dos Agentes
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not found")
        
    llm_provider = OpenAILLMProvider(api_key=api_key)
    logger = ConsoleLogger()
    
    # Agent 1
    anchoring_service = TemporalAnchoringService()
    # Threshold 0.60 (empirico, para evitar falsos NEW_EVENTs) e score combinado
    # texto+titulo. Ambos coincidem com os defaults da dataclass, mas sao passados
    # explicitamente para que a configuracao publicada fique visivel aqui.
    anchoring_config = TemporalAnchoringConfig(use_combined_score=True, similarity_threshold=0.60)
    agent_1 = TemporalAnchoringAgent(
        llm_provider=llm_provider,
        anchoring_service=anchoring_service,
        logger=logger,
        config=anchoring_config
    )
    
    # Agent 2
    consolidation_service = DummyConsolidationService()
    agent_2 = ConsolidationAgent(
        llm_provider=llm_provider,
        consolidation_service=consolidation_service,
        logger=logger
    )
    
    # Estado Cumulativo
    active_pericope = original_target_p
    pericope_results = {
        "target_pericope_id": original_target_p.pericope_id,
        "original_title": original_target_p.title,
        "original_text": original_target_p.text,
        "matches": [],
        "final_consolidated_title": None,
        "final_consolidated_text": None
    }

    new_events_found = []
    
    # Ordem de prioridade para consolidação incremental
    priority_order = [GospelSource.LUKE.value, GospelSource.MARK.value, GospelSource.JOHN.value]
    
    for source_name in priority_order:
        candidate_pericopes = state["references"].get(source_name)
        if not candidate_pericopes:
            continue
            
        try:
            source_enum = GospelSource(source_name)
        except ValueError:
            continue
            
        # Agente 1 compara o (possivelmente já consolidado) active_pericope com o candidato
        request_1 = TemporalAnchoringRequest(
            candidate_source=source_enum,
            candidate_summary=candidate_pericopes,
            target_source=GospelSource.MATTHEW,
            pericope=active_pericope, 
            position_in_source=idx
        )
        
        # Executa Agente 1 (Anchoring)
        result_1 = agent_1.execute(request_1)
        
        if result_1.decision == AnchoringDecision.MATCH:
            match_p = result_1.cluster.pericopes[0] # A primeira é a candidata
            print(f"  -> MATCH with {source_name}: {match_p.title} (Score: {result_1.cluster.representative_score:.4f})")
            
            # Executa Agente 2 (Consolidation)
            print(f"     -> Consolidating (Cumulative)...")
            request_2 = ConsolidationRequest(
                target_pericope=active_pericope, # Envia a versão corrente (pode já ser uma consolidação anterior)
                candidate_pericope=match_p
            )
            result_2 = agent_2.execute(request_2)
            
            # Atualiza o active_pericope com o novo texto consolidado
            new_title = result_2.draft.title
            new_text = result_2.draft.text
            
            # Cria um versículo "container" para o texto consolidado
            # Mantemos referência de capítulo/verso do original para validação, mas o texto é o novo
            ref_verse = active_pericope.verses[0]
            new_verse = Verse(
                chapter=ref_verse.chapter,
                number=ref_verse.number,
                text=new_text
            )
            
            # Cria nova instância de Pericope atualizada
            active_pericope = Pericope(
                pericope_id=active_pericope.pericope_id,
                gospel_source=active_pericope.gospel_source,
                title=new_title,
                scripture_range=active_pericope.scripture_range,
                verses=[new_verse],
                narrative_sequence=active_pericope.narrative_sequence,
                timeline_position=active_pericope.timeline_position,
                metadata=active_pericope.metadata
            )
            
            pericope_results["matches"].append({
                "source": source_name,
                "match_id": match_p.pericope_id,
                "match_title": match_p.title,
                "score": result_1.cluster.representative_score,
                "consolidated_title": new_title,
                "consolidated_text": new_text
            })
            
            # Constraint 2: Mark MATCH events as processed
            composite_key = f"{source_name}::{match_p.pericope_id}"
            state["processed_candidate_ids"].add(composite_key)

        else:
            # Em caso de NEW_EVENT, verificamos se existe um candidato específico que foi rejeitado
            # Em caso de NEW_EVENT, verificamos se existe um candidato específico que foi rejeitado
            if result_1.decision == AnchoringDecision.NEW_EVENT and getattr(result_1, 'candidate', None):
                candidate = result_1.candidate
                
                # Constraint 3: Deduplication Check
                composite_key = f"{source_name}::{candidate.pericope_id}"

                # FIX: Check if this candidate was ALREADY processed as a match in a previous step
                if composite_key in state["processed_candidate_ids"]:
                    # print(f"  -> Skipping ALREADY PROCESSED candidate: {candidate.title}")
                    continue
                
                # Check against local buffer + global buffer (less critical if tracking works, but explicit check requested)
                already_in_buffer = False
                all_current_new_events = state["new_events_buffer"] + new_events_found
                for ne in all_current_new_events:
                    if ne["source"] == source_name and ne["id"] == candidate.pericope_id:
                        already_in_buffer = True
                        break
                
                if already_in_buffer:
                    print(f"  -> Skipping duplicate NEW_EVENT: {candidate.title}")
                    continue

                print(f"  -> Captured NEW_EVENT from {source_name}: {candidate.title}")
                
                # Constraint 2: Mark as processed
                state["processed_candidate_ids"].add(composite_key)

                # Armazena o evento novo
                new_event_dto = {
                    "id": candidate.pericope_id,
                    "source": source_name,
                    "title": candidate.title,
                    "text": candidate.text,
                    "anchor_id": original_target_p.pericope_id, 
                    "anchor_index": idx
                }
                new_events_found.append(new_event_dto)
            
    # Salva o estado final da consolidação
    if active_pericope != original_target_p:
        pericope_results["final_consolidated_title"] = active_pericope.title
        pericope_results["final_consolidated_text"] = active_pericope.text
    else:
        pericope_results["final_consolidated_title"] = original_target_p.title
        pericope_results["final_consolidated_text"] = original_target_p.text

    # Incrementa index e adiciona resultado
    return {
        "current_index": idx + 1,
        "results": [pericope_results],
        "new_events_buffer": new_events_found,
        "processed_candidate_ids": state["processed_candidate_ids"]
    }

def harvest_orphans(state: BatchState) -> BatchState:
    """Constraint 4 & 6: Harvest Orphans and Append to Buffer"""
    print("\n--- Harvesting Orphan Events (Catch-All) ---")
    
    processed_ids = state.get("processed_candidate_ids", set())
    orphans_found = []
    
    # Priority order for grouping (Constraint 6)
    # 1. Luke, 2. Mark, 3. John
    priority_order = [GospelSource.LUKE.value, GospelSource.MARK.value, GospelSource.JOHN.value]
    
    for source_name in priority_order:
        candidates = state["references"].get(source_name, [])
        source_orphans = 0
        
        for p in candidates:
            composite_key = f"{source_name}::{p.pericope_id}"
            
            if composite_key not in processed_ids:
                # Found an orphan!
                # Constraint 3: Deduplication check (just in case)
                already_in_buffer = False
                for ne in state["new_events_buffer"]:
                     if ne["source"] == source_name and ne["id"] == p.pericope_id:
                        already_in_buffer = True
                        break
                
                if already_in_buffer:
                    continue
                    
                # Constraint 5: unanchored (anchor_id=None)
                new_event_dto = {
                    "id": p.pericope_id,
                    "source": source_name,
                    "title": p.title,
                    "text": p.text,
                    "anchor_id": None, 
                    "anchor_index": None
                }
                orphans_found.append(new_event_dto)
                processed_ids.add(composite_key)
                source_orphans += 1
        
        if source_orphans > 0:
            print(f"  -> Harvested {source_orphans} orphans from {source_name}")

    print(f"Total orphans harvested: {len(orphans_found)}")
    # Return updates
    return {
        "new_events_buffer": orphans_found,
        "processed_candidate_ids": processed_ids
    }

def organize_timeline(state: BatchState) -> BatchState:
    """Organiza a timeline final inserindo NEW_EVENTS."""
    print("\n--- Organizing Final Timeline ---")
    logger = ConsoleLogger()
    organizer = SimpleOrganizerAgent(logger=logger)
    
    final_timeline = organizer.execute(
        consolidated_timeline=state["results"],
        new_events=state["new_events_buffer"]
    )
    
    print(f"Final timeline organized with {len(final_timeline)} events.")
    return {"final_timeline": final_timeline}

def improve_fluency(state: BatchState) -> BatchState:
    """Agent 5: Improves narrative fluency by inserting connectors."""
    print("\n--- Improving Narrative Fluency (Agent 5) ---")
    
    # Check if final_timeline exists
    if not state.get("final_timeline"):
        print("[WARN] No final_timeline found. Skipping fluency.")
        return {"fluent_narrative": "", "fluency_metadata": {}}

    # Setup
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not found")
        
    llm_provider = OpenAILLMProvider(api_key=api_key)
    logger = ConsoleLogger()
    agent_5 = FluencyAgent(llm_provider=llm_provider, logger=logger)
    
    # Execute
    result = agent_5.execute(state["final_timeline"])
    
    print(f"Fluency pass complete. Connectors inserted: {result['fluency_metadata']['inserted_connectors_count']}")
    
    return {
        "fluent_narrative": result["fluent_narrative"],
        "fluency_metadata": result["fluency_metadata"]
    }

def save_results(state: BatchState):
    """Salva os resultados acumulados em um JSON, com versionamento automático."""
    print("\n--- Saving Results ---")
    
    # 1. Determine next version number
    output_dir = Path(root_dir) / "data" / "results" / "pipeline"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    existing_files = list(output_dir.glob("pipeline_results_v*.json"))
    max_version = 0
    for f in existing_files:
        try:
            # Extract number from pipeline_results_v{N}.json
            name_parts = f.stem.split("_v")
            if len(name_parts) == 2 and name_parts[1].isdigit():
                v = int(name_parts[1])
                if v > max_version:
                    max_version = v
        except Exception:
            pass
            
    next_version = max_version + 1
    
    json_filename = f"pipeline_results_v{next_version}.json"
    txt_filename = f"fluent_narrative_v{next_version}.txt"
    
    output_path = output_dir / json_filename
    
    output_data = {
        "results": state["results"],
        "new_events_buffer": state.get("new_events_buffer", []),
        "final_timeline": state.get("final_timeline", []),
        "fluent_narrative": state.get("fluent_narrative", ""),
        "fluency_metadata": state.get("fluency_metadata", {})
    }
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
        
    print(f"Results saved to {output_path}")

    # Save formatted fluent narrative to text file
    if state.get("fluency_metadata") and state.get("final_timeline"):
        txt_output_path = output_dir / txt_filename
        connectors = state["fluency_metadata"].get("connectors", [])
        events = state["final_timeline"]
        
        try:
            with open(txt_output_path, 'w', encoding='utf-8') as f:
                for i, event in enumerate(events):
                    text = event.get("text", "").strip()
                    
                    # Logic: connector[i] connects event i and i+1.
                    # So for event i, we prepend connector[i-1] if it exists.
                    prefix = ""
                    if i > 0:
                        conn_index = i - 1
                        if conn_index < len(connectors):
                            c = connectors[conn_index]
                            if c:
                                prefix = f"{c} "
                    
                    final_line = f"{prefix}{text}"
                    f.write(f"{final_line}\n")
            print(f"Fluent narrative saved to {txt_output_path}")
        except Exception as e:
            print(f"Error saving fluent narrative text: {e}")

    return state

# =================================================================================================
# DEFINIÇÃO DO GRAFO
# =================================================================================================

def should_continue(state: BatchState) -> str:
    """Decide se continua processando ou termina."""
    # NO LIMIT: Process all pericopes
    if state["current_index"] < len(state["target_pericopes"]):
        return "process_pericope"
    return "organize_timeline"

def main():
    # Configuração do Grafo
    workflow = StateGraph(BatchState)
    
    workflow.add_node("init_data", init_data)
    workflow.add_node("process_pericope", process_pericope)
    workflow.add_node("harvest_orphans", harvest_orphans)
    workflow.add_node("organize_timeline", organize_timeline)
    workflow.add_node("improve_fluency", improve_fluency)
    workflow.add_node("save_results", save_results)
    
    workflow.set_entry_point("init_data")
    
    workflow.add_edge("init_data", "process_pericope")
    
    workflow.add_conditional_edges(
        "process_pericope",
        should_continue,
        {
            "process_pericope": "process_pericope",
            "organize_timeline": "harvest_orphans"
        }
    )
    
    workflow.add_edge("harvest_orphans", "organize_timeline")
    
    workflow.add_edge("organize_timeline", "improve_fluency")
    workflow.add_edge("improve_fluency", "save_results")
    workflow.add_edge("save_results", END)
    
    # Memória em RAM
    memory = MemorySaver()
    
    app = workflow.compile(checkpointer=memory)
    
    # Configuração inicial (thread_id para persistência em memória)
    thread_config = {"configurable": {"thread_id": "1"}, "recursion_limit": 300}

    print("Starting Pipeline (Agent 1 + Agent 2 + Agent 4)...")
    
    # Execução
    initial_state = {
        "target_pericopes": [],
        "references": {},
        "current_index": 0,
        "results": [],
        "new_events_buffer": [],
        "final_timeline": []
    }
    
    for event in app.stream(initial_state, config=thread_config):
        pass
        
    print("Pipeline Execution Complete.")

if __name__ == "__main__":
    main()
