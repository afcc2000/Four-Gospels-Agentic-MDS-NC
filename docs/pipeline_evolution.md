# Relatório de Evolução do Pipeline: V1 a V4

Este documento registra a trajetória técnica do projeto de Consolidação dos Evangelhos, detalhando as decisões de arquitetura, correções de escopo e a implementação da estratégia final de "Full Coverage" (V4).

---

## 1. Arquitetura e Escopo: A Abordagem "Matthew-Centric"

### 1.1 Do Desenho Original ao MVP
O plano original (`workflow_graph.py`) previa uma orquestração complexa com 5 agentes autônomos e loops de revisão. Para viabilizar um MVP funcional e estável, tomou-se a decisão de:
1.  **Simplificar a Orquestração:** Substituir o grafo complexo por um script linear robusto (`run_pipeline.py`).
2.  **Reduzir Agentes Ativos:** Focar inicialmente apenas na Ancoragem (Agent 1) e Consolidação (Agent 2).
3.  **Adotar Backbone Mateus:** Utilizar o Evangelho de Mateus como a "espinha dorsal" cronológica, iterando sequencialmente sobre suas perícopes e buscando paralelos nos outros evangelhos.

### 1.2 O "Buraco Metodológico" (Leak V3)
A abordagem centrada em Mateus introduziu um risco crítico identificado na versão V3: **Eventos Exclusivos**. Se um evento (ex: "O Fariseu e o Publicano") existe apenas em Lucas e não tem âncora em Mateus, o loop principal simplesmente o ignoraria. Isso resultava em um "vazamento" de conteúdo, onde o resumo final ficava incompleto em relação ao corpus total.

---

## 2. Catch-All Strategy (Full Coverage) [Novo em V4]

Para sanar o buraco metodológico sem abandonar a estabilidade do backbone Mateus, implementou-se em V4 uma **Fase de Coleta (Harvesting Phase)** ao final do processo.

### 2.1 Rastreamento Estrito de Consumo
Cada vez que o **Agente 1** processa um candidato, ele toma uma decisão definitiva:
*   **MATCH:** O candidato é fundido ao evento de Mateus.
*   **NEW_EVENT (Anchored):** O candidato é inserido imediatamente após o evento de Mateus.
*   **REJECTED:** O candidato não é pertinente ao contexto atual.

Para garantir que nenhum evento seja perdido ou duplicado, implementou-se um tracking rigoroso via **chaves compostas**:
> `processed_candidate_ids.add(f"{SOURCE}::{PERICOPE_ID}")` (ex: `LUKE::luke-1-5-1-25`)

### 2.2 Nó `harvest_orphans`
Ao final do loop principal, o pipeline executa o nó `harvest_orphans`, que:
1.  Varre todas as perícopes de Lucas, Marcos e João.
2.  Verifica se a chave `SOURCE::ID` já está no set de processados.
3.  Se **não** estiver, o evento é capturado como **Orphan (Unanchored NEW_EVENT)**.
4.  Estes eventos recebem `anchor_id=None`.

### 2.3 Regras de Posicionamento (Organização)
*   **Anchored NEW_EVENTS:** Inseridos imediatamente após sua âncora, preservando o fluxo narrativo local descoberto pelo Agente 1.
*   **Unanchored Orphans:** Agrupados ao final da timeline, ordenados por evangelho (Lucas → Marcos → João).
    *   *Decisão:* Não tentar "adivinhar" a posição cronológica de órfãos sem âncora firme (sem interpolação via LLM por enquanto) para evitar alucinações de ordem. Garante-se a **presença** do texto, mesmo que deslocado para o final.

---

## 3. Visão Geral das Versões (Pipeline Evolution)

### V1: MVP (Proof of Concept)
*   **Status:** Funcional mas instável.
*   **Escopo:** Subset limitado de perícopes.
*   **Limitação:** Sem persistência de estado (falhas perdiam tudo).
*   **Output:** Logs brutos.

#### Análise de Resultados (V1)
*   **Amostra:** 5 Perícopes de Mateus (Cap 1-2).
*   **Consolidação:** Identificou 5 matches básicos (Paralelos óbvios).
*   **Novos Eventos:** 0 (Não implementado).
*   **Conclusão:** Validou que o LLM conseguia comparar textos, mas a arquitetura era frágil.

### V2: Estabilização
*   **Status:** Estrutura consolidada.
*   **Melhorias:** 
    *   Introdução de `BatchState` para gestão de memória.
    *   Outputs estruturados em JSON (`pipeline_results.json`).
    *   Consolidação incremental funcional (Mateus + Lucas = R1; R1 + Marcos = R2).

#### Análise de Resultados (V2)
*   **Amostra:** 5 Perícopes de Mateus.
*   **Consolidação:** 5 Matches (3 com Lucas, 2 com Marcos, 1 com João).
*   **Estabilidade:** O sistema não quebrou, provando que o `BatchState` funcionava.
*   **Novos Eventos:** 0 (Ainda ignorando material exclusivo fora de Mateus).

### V3: Full Run (The "Leaky" Version)
*   **Status:** Execução completa em todo o dataset.
*   **Descoberta:** Ao processar o evangelho inteiro, ficou evidente que parcerias exclusivas de outros evangelhos estavam sendo descartadas silenciosamente.
*   **Evidência:** `data/results/pipeline/fluent_narrative_v3.txt` (gerado com prefixos de linha incorretos "1: ...").

#### Análise de Resultados (V3)
*   **Corpus:** Mateus Completo (28 Perícopes Base).
*   **Total de Blocos na Saída:** 28 (Exatamente igual ao número de bases).
*   **Matches Consolidados:** 39 (O sistema fundiu corretamente os paralelos).
*   **Novos Eventos:** 0.
    *   **Diagnóstico:** Todo o material exclusivo de Lucas, Marcos e João que não tinha paralelo em Mateus foi DESCARTADO. Isso confirmou a falha metodológica do design "Matthew-Centric" puro.

### V4: Full Coverage & Format Fix
*   **Status:** Executado.
*   **Mudanças:**
    *   **Catch-All:** Implementado para garantir 100% de recall.
    *   **Format Fix:** Tentativa de limpar `fluent_narrative.txt`.
*   **Resultado:**
    *   O narrativo visualmente melhorou (sem prefixos de linha), MAS...
    *   **Falha Crítica:** Detectou-se "vazamento" de JSON cru no texto final. O modelo de consolidação às vezes retornava strings JSON malformadas que o parser não tratava, escrevendo `{ "consolidated_text": ... }` diretamente no livro.

#### Análise de Resultados (V4)
*   **Estatística:** Idêntica à V3 (28 Blocos, 0 Novos Eventos no JSON).
*   **Problema:** Embora o código do Catch-All estivesse presente, a execução falhou em persistir os dados ou a lógica de captura foi abortada por erros de JSON antes de salvar o buffer.
*   **Conclusão:** A versão foi um "falso positivo" de funcionalidade; melhorou o texto mas não resolveu a cobertura.

### V5: The "Duplication" Incident (Massive Recall)
*   **Status:** Executado e Analisado.
*   **Mudanças:**
    *   **Fix de JSON:** Implementado fallback robusto (Regex + Try/Except) no `agent_2_consolidation.py` para impedir JSON cru no texto.
    *   **Refinamento do Catch-All:** Aumentada a agressividade na captura de eventos.
*   **Resultado:**
    *   **Sucesso:** Nenhum JSON cru no texto.
    *   **Falha Crítica:** O output final (`fluent_narrative_v5.txt`) ficou estranhamente curto (81 linhas vs 141 do Golden Sample), mas a timeline interna explodiu para 69 eventos (vs ~20 esperados).
    *   **Diagnóstico:** Descobriu-se um bug severo de lógica no *pipeline loop*. O sistema capturava corretamente um evento como `MATCH` (ex: Entrada Triunfal), mas falhava em marcar esse ID como "processado" para as iterações seguintes. Resultado: o mesmo evento era capturado novamente como `NEW_EVENT` (duplicata) em passos subsequentes.
    *   **Conclusão:** Alta cobertura, mas precisão desastrosa devido à duplicação.

#### Análise de Resultados (V5)
*   **Observabilidade Comprometida:** O arquivo `pipeline_results_v5.json` listou 0 "New Events" no buffer explícito, pois o código de salvamento estava incompleto.
*   **Realidade no Texto:** A análise do `final_timeline` revelou **69 Blocos**.
    *   28 Mateus (Correto).
    *   ~41 "Novos Eventos" (Muitos dos quais eram apenas duplicatas de eventos já consolidados).
*   **Lição Aprendida:** "Coverage" sem "Deduplication" cria ruído inaceitável. É necessário "remember what you matched".

### V6: The "Deduplication" Fix [Validado]
*   **Status:** Sucesso Completo.
*   **Mudanças:**
    *   **Correção de Lógica (`run_pipeline.py`):** Adicionada verificação estrita `if composite_key in processed_candidate_ids: continue` dentro do bloco de tratamento de `NEW_EVENT`.
    *   **Observabilidade:** O buffer de novos eventos (`new_events_buffer`) agora é salvo explicitamente no JSON de saída para auditoria.
*   **Resultado:**
    *   **Deduplicação Confirmada:** O evento "Triumphal Entry" (Marcos/João), que antes aparecia duplicado, agora foi corretamente consolidado apenas no passo 1.
    *   **Full Coverage Mantida:** O script `verify_completeness.py` confirmou que 100% dos eventos candidatos (Matches + New Events) estão presentes no output.
    *   **Timeline Estável:** 66 eventos finais (soma correta de ~20 perícopes base + ~46 eventos complementares únicos de Lucas/João).

---

## 5. Logs e Evidências

### V5 Post-Mortem (Evidências do Erro)
Durante a análise da V5, o script `analyze_v5_json.py` revelou:
*   **Total de Eventos na Timeline:** 69 (muito acima do esperado, com duplicatas óbvias).
*   **Padrão de Falha:**
    1.  `matthew-21-1` (Entrada) -> MATCH com `mark-11-1`.
    2.  `matthew-21-12` (Templo) -> `mark-11-1` (Entrada) capturado DE NOVO como `NEW_EVENT`.

### V6 Validation (Sucesso)
O relatório `analysis_report_v6.txt` mostra:
*   **Total de Eventos:** 66.
*   **Correção:** O evento `mark-11-1` aparece APENAS consolidado no ID 1, e não reaparece como `NEW_EVENT`.
*   **Preenchimento:** Órfãos como "Parable of the Wicked Tenants" (Lucas) foram capturados corretamente como `NEW_EVENT` (ID 4) após a Fig Tree.

#### Distribuição de Conteúdo (Content Breakdown)
Análise detalhada do corpus processado na V6:

1.  **Mateus (Backbone):**
    *   Total Processado: 28 perícopes.
    *   **Com Paralelos (Consolidado):** 23 perícopes (encontraram match em Mc/Lc/Jo).
    *   **Exclusivos (Unique):** 5 perícopes (ex: *Parábola das Bodas*, *O Fim de Judas*).
2.  **Novos Eventos (Adições Únicas):**
    *   Eventos de outros evangelhos sem paralelo em Mateus, adicionados à narrativa:
        *   **Lucas:** 12 Eventos.
        *   **Marcos:** 9 Eventos.
        *   **João:** 17 Eventos.
    *   **Total de Adições:** 38 novos blocos narrativos.
3.  **Resultado Final:**
    *   A soma (28 Mateus + 38 Novos) gera a timeline de **66 eventos únicos**, cobrindo 100% do material fornecido sem redundância.

---

## 6. Evolução das Métricas Automáticas (BertScore)

> ⚠️ **Números obsoletos — não cite esta tabela.** Os valores abaixo (F1 ≈ 0,77) não correspondem à saída dos scripts atuais, que dão ≈0,94, e a configuração que os produziu não foi registrada. Use a seção **Resultados** do `README.md` como fonte canônica; para o método, veja *BERTScore em documentos longos* no mesmo arquivo.

Abaixo apresentamos a evolução das métricas de similaridade (F1, Precision, Recall) calculadas contra o *Golden Sample* para cada versão do pipeline.

| Versão | F1 Score 🏆 | Precision | Recall | Notas |
| :--- | :--- | :--- | :--- | :--- |
| **v6** | **0.7677** | 0.7777 | 0.7579 | Dedup Fix. Leve queda no F1, mas alta fidelidade estrutural. |
| **v5** | 0.7702 | 0.7809 | 0.7598 | "Duplication Incident". Recall inflado artificialmente por duplicatas. |
| **v4** | 0.7736 | 0.7833 | 0.7640 | Full Coverage (Leaky). |
| **v3** | 0.7749 | 0.7862 | 0.7639 | Baseline "Matthew-Centric". |
| **v2** | 0.7728 | 0.7834 | 0.7625 | Estabilização. |
| **v1** | 0.7791 | 0.7908 | 0.7678 | MVP (Amostra pequena, métricas não comparáveis diretamente com Full Run). |

> **Nota:** As versões inciais (V1) operavam sobre subsets menores, o que explica pontuações ligeiramente mais altas (menos ruído). A estabilidade do F1 em torno de 0.77 nas versões completas (V3-V6) demonstra consistência no conteúdo, com a V6 corrigindo a estrutura sem perda significativa de semântica.


## 7. Próximos Passos (Roadmap Futuro)

1.  **Avaliação Qualitativa:** Ler o `fluent_narrative_v6.txt` para avaliar a fluência das transições geradas pelo Agente 5.
2.  **Métricas Automáticas:** [Concluído] Implementado cálculo de BertScore para comparação histórica.
3.  **Refinamento de "Orphans":** Melhorar o posicionamento de eventos sem âncora (atualmente agrupados no final).

