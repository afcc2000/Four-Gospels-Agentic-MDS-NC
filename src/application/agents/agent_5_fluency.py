import json
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
from src.application.ports import ILLMProvider, ILogger
from langfuse.langchain import CallbackHandler

@dataclass
class FluencyConfig:
    context_window_size: int = 300  # Number of characters for the deterministic window
    model_name: str = "gpt-4o"

class FluencyAgent:
    def __init__(
        self,
        llm_provider: ILLMProvider,
        logger: ILogger,
        config: FluencyConfig = FluencyConfig()
    ):
        self.llm_provider = llm_provider
        self.logger = logger
        self.config = config
        self._langfuse_handler = CallbackHandler()

    def execute(self, final_timeline: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Executes the fluency improvement process.
        
        Args:
            final_timeline: List of event dictionaries from Agent 4.
            
        Returns:
            Dict containing:
            - 'fluent_narrative': The final concatenated string.
            - 'fluency_metadata': Details about inserted connectors.
        """
        self.logger.info("Starting Agent 5 (Fluency) execution...")
        
        if not final_timeline:
            self.logger.warning("Agent 5 received empty timeline.")
            return {"fluent_narrative": "", "fluency_metadata": {}}

        # 1. Identify transition points and generate connectors
        connectors = self._generate_connectors(final_timeline)
        
        # 2. Assemble the final narrative
        fluent_narrative = self._assemble_narrative(final_timeline, connectors)
        
        # 3. Verify integrity
        self._verify_integrity(final_timeline, fluent_narrative)
        
        self.logger.info(f"Agent 5 completed. Generated narrative length: {len(fluent_narrative)}")
        
        inserted_count = len([c for c in connectors if c])
        return {
            "fluent_narrative": fluent_narrative,
            "fluency_metadata": {
                "inserted_connectors_count": inserted_count,
                "total_events": len(final_timeline),
                "connectors": connectors
            }
        }

    def _generate_connectors(self, timeline: List[Dict[str, Any]]) -> List[Optional[str]]:
        """
        Generates connectors for each pair of adjacent events.
        Returns a list where list[i] is the connector between event[i] and event[i+1].
        """
        connectors: List[Optional[str]] = []
        
        # We will batch the requests or do them one by one?
        # For simplicity and control, let's do one request per pair or small batches.
        # Given the "Connector-Only" requirement, let's try to batch a few to save calls,
        # or do 1 big call if the list is small. 
        # But wait, looking at pipeline_results, there are ~50-100 events. 
        # A single prompt with ALL pairs might be too long/confusing. 
        # Let's batch by 5 pairs or just do a loop (easier to implement reliably).
        # Let's do a loop for now (or a single batch if small enough).
        # To be safe and adhere to "Parsimony", let's process them in chunks.
        
        pairs_to_process = []
        for i in range(len(timeline) - 1):
            event_a = timeline[i]
            event_b = timeline[i+1]
            
            # Deterministic Snippets
            snippet_a = event_a["text"][-self.config.context_window_size:]
            snippet_b = event_b["text"][:self.config.context_window_size]
            
            pairs_to_process.append({
                "index": i, # Connector after event i
                "event_a_title": event_a.get("title", ""),
                "event_a_end": snippet_a,
                "event_b_title": event_b.get("title", ""),
                "event_b_start": snippet_b
            })

        if not pairs_to_process:
            return []

        # Prompt Construction
        prompt = self._build_prompt(pairs_to_process)
        
        # Call LLM
        response_text = self.llm_provider.generate(
            prompt,
            options={
                "callbacks": [self._langfuse_handler],
                "tags": ["agent_5_fluency"]
            }
        )
        
        # Parse Response
        response_json = self._parse_json(response_text)
        transitions_map = {item["index"]: item["connector"] for item in response_json.get("transitions", [])}
        
        # Fill the ordered list
        for i in range(len(timeline) - 1):
            connector = transitions_map.get(i)
            # Normalize: Empty string or None means no connector
            if connector and connector.strip() == "":
                connector = None
            connectors.append(connector)
            
        return connectors

    def _build_prompt(self, pairs: List[Dict]) -> str:
        """Monta o prompt de conectores.

        As quatro categorias (temporal / adversativa / causal / nula) sao
        enumeradas conforme a Secao 3.2.4 do artigo.

        ATENCAO: os artefatos v1-v6 em data/results/pipeline/ foram gerados com a
        versao anterior deste prompt, que nao enumerava categorias. Reexecutar a
        pipeline pode produzir conectores diferentes dos publicados.
        """
        instructions = (
            "You are a narrative flow specialist. Your goal is to turn a sequence of distinct biblical events into a FLUID STORY.\n"
            "The reader should not feel like they are reading a 'patchwork', but a continuous narrative.\n"
            "output JSON format: { \"transitions\": [ { \"index\": <int>, \"connector\": <string|null> }, ... ] }\n\n"
            "RULES:\n"
            "1. **DO NOT REWRITE** the event texts. ONLY provide the connecting phrase.\n"
            "2. **CATEGORIES**: every connector must fall into one of four categories:\n"
            "   - TEMPORAL: 'The next day', 'Later', 'After this', 'Then'\n"
            "   - ADVERSATIVE: 'However', 'Meanwhile', 'Yet'\n"
            "   - CAUSAL: 'Because of this', 'Therefore', 'As a result'\n"
            "   - NULL: return null when the transition already flows naturally.\n"
            "3. **PARSIMONY**: Use as FEW words as possible.\n"
            "4. **NECESSITY**: Only add a connector if the jump is abrupt.\n"
            "5. **VARIETY**: Avoid repetitive connectors (don't use 'Then' 10 times in a row).\n"
            "6. **NO NEW FACTS**: Only logic/time transitions.\n\n"
            "PAIRS TO EVALUATE:\n"
        )
        
        pairs_text = json.dumps(pairs, indent=2)
        return instructions + pairs_text

    def _parse_json(self, response: str) -> Dict[str, Any]:
        cleaned = response.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`\n")
            if cleaned.startswith("json"):
                cleaned = cleaned[4:]
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            self.logger.error(f"Failed to parse Agent 5 JSON response: {response}")
            return {"transitions": []}

    def _assemble_narrative(self, timeline: List[Dict[str, Any]], connectors: List[Optional[str]]) -> str:
        narrative_parts = []
        
        for i, event in enumerate(timeline):
            narrative_parts.append(event["text"])
            
            # If there is a next event, check for connector
            if i < len(connectors):
                connector = connectors[i]
                if connector:
                    # heuristic: Add space before connector if not present (usually it is a new sentence)
                    # and space after.
                    narrative_parts.append(f" {connector} ")
                else:
                    # just a space between events
                    narrative_parts.append(" ")
                    
        return "".join(narrative_parts).strip()

    def _verify_integrity(self, timeline: List[Dict[str, Any]], fluid_narrative: str):
        """
        Verifies that every text in the original timeline exists in the fluid narrative,
        in the correct order.
        """
        current_pos = 0
        self.logger.info("Verifying narrative integrity...")
        
        for i, event in enumerate(timeline):
            original_text = event["text"]
            # We assume exact match. 
            # Note: If _assemble_narrative modifies spacing around the text, find might fail if we search 
            # for the text including boundary spaces. But here we search for the raw text block.
            
            found_index = fluid_narrative.find(original_text, current_pos)
            
            if found_index == -1:
                error_msg = f"Integrity Check Failed! Event {i} ({event.get('title')}) text was modified or lost."
                self.logger.error(error_msg)
                # Dump snippets for debugging
                self.logger.error(f"Looking for: {original_text[:50]}...")
                self.logger.error(f"Context at pos {current_pos}: {fluid_narrative[current_pos:current_pos+100]}...")
                raise ValueError(error_msg)
            
            # Update position to ensure order
            current_pos = found_index + len(original_text)
            
        self.logger.info("Integrity Verification PASSED. All event texts are present and ordered.")
