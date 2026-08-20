from typing import List, Dict, Any
from src.application.ports import ILogger

class SimpleOrganizerAgent:
    """
    Agente 4 (Simples/Organizer).
    Responsável por organizar a narrativa final, inserindo eventos 'NEW_EVENT'
    de forma extrativa logo após seus respectivos âncoras de Mateus.
    
    Este agente é determinístico e não utiliza LLM.
    """

    def __init__(self, logger: ILogger) -> None:
        self._logger = logger

    def execute(self, consolidated_timeline: List[Dict[str, Any]], new_events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Gera a linha do tempo final unificada.
        
        Args:
            consolidated_timeline: Lista de eventos baseados em Mateus (já consolidados).
            new_events: Lista de eventos 'NEW_EVENT' capturados durante o processo.
            
        Returns:
            Lista plana de todos os eventos em ordem narrativa.
        """
        self._logger.info("Starting Simple Organizer Agent execution...")
        
        final_timeline = []
        
        # Otimização: Criar um mapa de new_events por anchor_id para acesso rápido
        # Preserva a ordem de inserção (estabilidade do sort/group)
        new_events_map: Dict[str, List[Dict[str, Any]]] = {}
        unanchored_events = []
        for event in new_events:
            anchor_id = event.get("anchor_id")
            if anchor_id:
                if anchor_id not in new_events_map:
                    new_events_map[anchor_id] = []
                new_events_map[anchor_id].append(event)
            else:
                self._logger.info(f"Collected unanchored event (orphan): {event.get('title')}")
                unanchored_events.append(event)
        
        # Itera sobre a linha do tempo principal (Mateus)
        for matthew_event in consolidated_timeline:
            # 1. Adiciona o evento de Mateus (Consolidado)
            # Garante que tenha o tipo definido
            matthew_event_copy = matthew_event.copy()
            matthew_event_copy["event_type"] = "CONSOLIDATED"
            # Normalize fields for consistency with NEW_EVENT
            matthew_event_copy["title"] = matthew_event.get("final_consolidated_title") or matthew_event.get("original_title")
            matthew_event_copy["text"] = matthew_event.get("final_consolidated_text") or matthew_event.get("original_text")
            
            final_timeline.append(matthew_event_copy)
            
            # 2. Verifica se existem NEW_EVENTS ancorados aqui
            matthew_id = matthew_event.get("target_pericope_id")
            if matthew_id and matthew_id in new_events_map:
                related_new_events = new_events_map[matthew_id]
                self._logger.info(f"Inserting {len(related_new_events)} new events after anchor {matthew_id}")
                
                for ne in related_new_events:
                    # Prepara o objeto do evento novo
                    # Mantém a estrutura extrativa
                    ne_copy = ne.copy()
                    ne_copy["event_type"] = "NEW_EVENT"
                    final_timeline.append(ne_copy)

        # Append unanchored events at the end
        if unanchored_events:
            self._logger.info(f"Appending {len(unanchored_events)} unanchored events to the end of timeline.")
            for ne in unanchored_events:
                 ne_copy = ne.copy()
                 ne_copy["event_type"] = "NEW_EVENT"
                 final_timeline.append(ne_copy)
                    
        self._logger.info(f"Organization complete. Total events: {len(final_timeline)}")
        return final_timeline
