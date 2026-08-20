# Agentic Multi-Document Summarization with Anchoring and Consolidation of Parallel Events

> **An Experiment with the Four Gospels**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)]()
[![LangGraph](https://img.shields.io/badge/LangGraph-1.0.3-success.svg)]()
[![LLM](https://img.shields.io/badge/LLM-GPT--4o-black.svg)]()
[![License](https://img.shields.io/badge/license-MIT-lightgrey.svg)]()

---

## Índice

- [Arquitetura](#arquitetura)
  - [Grafo de orquestração](#grafo-de-orquestração)
  - [Estado compartilhado](#estado-compartilhado)
  - [Agente 1 — Ancoragem de eventos](#agente-1--ancoragem-de-eventos)
  - [Agente 2 — Consolidação abstrativa](#agente-2--consolidação-abstrativa)
  - [Nó `harvest_orphans`](#nó-harvest_orphans)
  - [Agente 3 — Organizador de narrativa](#agente-3--organizador-de-narrativa)
  - [Agente 4 — Fluência e coesão](#agente-4--fluência-e-coesão)
- [Corpus](#corpus)
- [Referências de avaliação](#referências-de-avaliação)
- [Instalação](#instalação)
- [Reproduzindo o experimento](#reproduzindo-o-experimento)
- [Notas de método](#notas-de-método)
- [Resultados](#resultados)
- [Armadilhas de replicação](#armadilhas-de-replicação)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Citação](#citação)
- [Licença](#licença)

---

## Arquitetura

Todo o fluxo executado no experimento vive em **`src/application/agents/run_pipeline.py`**: é ele que monta o `StateGraph`, instancia os agentes e define a ordem das operações.

> **Numeração dos arquivos.** O artigo numera os agentes de 1 a 4. Os arquivos preservam uma numeração histórica, de quando o desenho previa cinco agentes. Não existe `agent_3_*.py`.
>
> | Artigo | Arquivo | Classe | LLM |
> | :-- | :-- | :-- | :-: |
> | Agente 1 — Ancoragem | `agent_1_anchoring.py` | `TemporalAnchoringAgent` | ✅ |
> | Agente 2 — Consolidação | `agent_2_consolidation.py` | `ConsolidationAgent` | ✅ |
> | Agente 3 — Organizador | `agent_4_simple.py` | `SimpleOrganizerAgent` | ❌ |
> | Agente 4 — Fluência | `agent_5_fluency.py` | `FluencyAgent` | ✅ |

### Grafo de orquestração

```mermaid
flowchart TD
    START([entry]) --> INIT["<b>init_data</b><br/>4 XML → entidades Pericope"]
    INIT --> PROC["<b>process_pericope</b><br/>1 perícope de Mateus por iteração<br/>Agente 1 → Agente 2, cumulativo"]
    PROC --> COND{"index &lt; 28 ?"}
    COND -->|sim| PROC
    COND -->|não| HARV["<b>harvest_orphans</b><br/>varredura: o que nunca foi tocado"]
    HARV --> ORG["<b>organize_timeline</b><br/>Agente 3 — determinístico"]
    ORG --> FLU["<b>improve_fluency</b><br/>Agente 4"]
    FLU --> SAVE["<b>save_results</b><br/>JSON + TXT versionados"]
    SAVE --> FIM([END])
```

`langgraph.graph.StateGraph` com `MemorySaver` (checkpoint em RAM, `thread_id="1"`) e `recursion_limit=300`. O laço `process_pericope → process_pericope` executa 28 vezes, uma por perícope de Mateus.

### Estado compartilhado

```python
class BatchState(TypedDict):
    target_pericopes: List[Pericope]              # 28 perícopes de Mateus
    references: Dict[str, List[Pericope]]         # {"luke": [...], "mark": [...], "john": [...]}
    current_index: int
    results: Annotated[List[Dict], operator.add]            # append-only
    new_events_buffer: Annotated[List[Dict], operator.add]  # append-only
    final_timeline: List[Dict]
    fluent_narrative: str
    fluency_metadata: Dict
    processed_candidate_ids: Set[str]             # chaves "{fonte}::{pericope_id}"
```

**Mateus é a espinha dorsal.** O laço itera sobre as 28 perícopes de Mateus na ordem canônica e, para cada uma, procura paralelos em **Lucas → Marcos → João**, nessa ordem fixa (`run_pipeline.py:209`). A ordem importa: a consolidação é cumulativa, então o Agente 1 da rodada seguinte compara o candidato contra o texto **já consolidado**, não contra o Mateus original.

---

### Agente 1 — Ancoragem de eventos

`src/application/agents/agent_1_anchoring.py` · `TemporalAnchoringAgent`

Decide se um evangelho secundário contém uma perícope que descreve o evento em análise (`MATCH`) ou se o melhor candidato é distinto (`NEW_EVENT`). É o roteador: `MATCH` aciona o Agente 2, `NEW_EVENT` manda a perícope para o *buffer*.

**Estágio 1 — filtro por *embeddings*.** Percorre todas as candidatas da fonte e guarda a de maior pontuação. Configuração efetiva (`run_pipeline.py:181`):

```python
TemporalAnchoringConfig(use_combined_score=True, similarity_threshold=0.60)
```

Modelo: `google/embeddinggemma-300m` local (`experiments/comparison_methods/gemma_local_embedder.py`), *mean pooling* sobre `last_hidden_state`, normalização L2, truncagem em 2048 tokens. A escolha foi precedida da comparação com TF-IDF, Levenshtein e Jaccard — os scripts estão em `experiments/comparison_methods/`.

**Estágio 2 — decisão pelo LLM.** Só se `score >= 0.60` o candidato vai ao GPT-4o, o que limita as chamadas a no máximo uma por (perícope de Mateus × fonte). Os textos entram truncados em **1.000 caracteres** (`_prepare_excerpt`).

**Prompt literal** (`_PROMPT_TEMPLATE`):

```text
You are an expert in Gospel textual analysis.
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
{
    "decision": "MATCH" or "NEW_EVENT",
    "confidence": <float between 0.0 and 1.0>,
    "justification": "brief explanation of why"
}
```

Existe uma variante `use_title_only` (`_TITLE_ONLY_PROMPT_TEMPLATE`), usada **apenas** nos experimentos de otimização — não na execução do artigo.

**Parse.** `_extract_json_payload` tenta o parse direto (removendo cercas Markdown) e, se falhar, varre a resposta buscando o primeiro bloco `{...}` com chaves balanceadas. A chamada é tentada **duas vezes**; se ambas falharem, assume `NEW_EVENT` com `confidence=0.0` e registra `anchoring.llm_response_unparseable`.

> O campo `score` gravado em `results[].matches[]` é a **confiança do LLM**, não a similaridade de cosseno (`TemporalCluster.representative_score = llm_decision.confidence`). A similaridade dos *embeddings* não é persistida em nenhum artefato.

---

### Agente 2 — Consolidação abstrativa

`src/application/agents/agent_2_consolidation.py` · `ConsolidationAgent`

Funde dois relatos equivalentes em um texto único. **A operação é incremental:** a cada correspondência a versão consolidada substitui a anterior, então um episódio narrado pelos quatro evangelhos é enriquecido em passagens sucessivas.

```
Mateus ─(+Lucas)→ C₁ ─(+Marcos)→ C₂ ─(+João)→ C₃
```

O texto consolidado é embrulhado em um `Verse` "contêiner" que preserva capítulo e versículo do original; `pericope_id`, `scripture_range` e posição na linha do tempo permanecem os de Mateus. Diferente do Agente 1, os textos entram **completos, sem truncagem**.

**Prompt literal** (`_CONSOLIDATION_PROMPT`):

```text
You are an expert in harmonizing biblical texts.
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
{
    "consolidated_title": "Descriptive Harmonized Title",
    "consolidated_text": "Complete enriched text..."
}
```

**Recuperação de falhas de parse**, em três níveis: `json.loads` → extração por regex de `consolidated_title`/`consolidated_text` (com `re.DOTALL`) → *fallback* seguro que devolve o texto original do alvo, **sem consolidação**. O terceiro nível é silencioso no artefato: uma consolidação que falhou por completo é indistinguível de uma perícope sem paralelo.

---

### Nó `harvest_orphans`

`run_pipeline.py:341-392`. Não é agente e não usa LLM, mas é o mecanismo da estratégia de *Full Coverage*: ao final do laço, varre as três fontes secundárias e captura tudo que não estiver em `processed_candidate_ids`.

```python
for source_name in [LUKE, MARK, JOHN]:
    for p in state["references"][source_name]:
        if f"{source_name}::{p.pericope_id}" not in processed_ids:
            orphans_found.append({..., "anchor_id": None, "anchor_index": None})
```

Órfãos recebem `anchor_id=None`, a marca de que não têm vínculo posicional. Na V6 foram **17**: 4 de Lucas, 5 de Marcos, 8 de João.

---

### Agente 3 — Organizador de narrativa

`src/application/agents/agent_4_simple.py` · `SimpleOrganizerAgent` · **não usa LLM**

Algoritmo determinístico que monta a linha do tempo definitiva:

1. Particiona `new_events` em **ancorados** (agrupados por `anchor_id`, preservando ordem de inserção) e **órfãos**.
2. Percorre a linha consolidada; para cada evento de Mateus insere o consolidado (`event_type="CONSOLIDATED"`, com `title`/`text` de `final_consolidated_*` e *fallback* para os campos originais) e, logo em seguida, todos os `NEW_EVENT` cujo `anchor_id` aponte para ele.
3. Anexa os órfãos ao **final**, agrupados por evangelho (Lucas → Marcos → João).

Composição da V6: **28** `CONSOLIDATED` + **21** `NEW_EVENT` ancorados + **17** órfãos = **66** eventos.

---

### Agente 4 — Fluência e coesão

`src/application/agents/agent_5_fluency.py` · `FluencyAgent`

Recompõe os eventos discretos em texto corrido sem alterar conteúdo. Não submete a narrativa inteira ao modelo: monta **pares locais de transição** com os últimos 300 caracteres de um evento, os primeiros 300 do seguinte e os respectivos títulos (`FluencyConfig.context_window_size = 300`). Os 65 pares (para 66 eventos) vão em **uma única chamada**, serializados como JSON.

**Prompt literal** (`_build_prompt`):

```text
You are a narrative flow specialist. Your goal is to turn a sequence of distinct biblical events into a FLUID STORY.
The reader should not feel like they are reading a 'patchwork', but a continuous narrative.
output JSON format: { "transitions": [ { "index": <int>, "connector": <string|null> }, ... ] }

RULES:
1. **DO NOT REWRITE** the event texts. ONLY provide the connecting phrase.
2. **CATEGORIES**: every connector must fall into one of four categories:
   - TEMPORAL: 'The next day', 'Later', 'After this', 'Then'
   - ADVERSATIVE: 'However', 'Meanwhile', 'Yet'
   - CAUSAL: 'Because of this', 'Therefore', 'As a result'
   - NULL: return null when the transition already flows naturally.
3. **PARSIMONY**: Use as FEW words as possible.
4. **NECESSITY**: Only add a connector if the jump is abrupt.
5. **VARIETY**: Avoid repetitive connectors (don't use 'Then' 10 times in a row).
6. **NO NEW FACTS**: Only logic/time transitions.

PAIRS TO EVALUATE:
[JSON com os pares: index, event_a_title, event_a_end, event_b_title, event_b_start]
```

> ⚠️ **Os artefatos v1–v6 foram gerados com a versão anterior deste prompt**, que não enumerava as quatro categorias. Reexecutar a pipeline pode produzir conectores diferentes dos publicados. A nota também está no *docstring* de `_build_prompt`.

A montagem final (`_assemble_narrative`) intercala os textos originais de `final_timeline` com os conectores; da resposta do LLM usa-se apenas a string do conector. `_verify_integrity` confere por busca exata de substring que todo texto de evento está presente e na ordem correta, levantando `ValueError` caso contrário.

**Dois formatos de saída**, montados por códigos distintos — atenção ao replicar:

| Artefato | Montado por | Separador |
| :-- | :-- | :-- |
| `pipeline_results_v{N}.json → fluent_narrative` | `FluencyAgent._assemble_narrative` | espaço simples |
| `fluent_narrative_v{N}.txt` | `run_pipeline.save_results` | quebra de linha |

**A avaliação usa o `.txt`** (`evaluate_everything_final.py:121`).

---

## Corpus

Relatos da Semana Santa nos quatro Evangelhos, *New International Version*, pré-estruturados em XML com marcação de livro, capítulo, versículo e perícopes.

| Evangelho | Arquivo | Capítulos | Versículos | Perícopes | Papel |
| :-- | :-- | :-- | --: | --: | :-- |
| Mateus | `NIV_Matthew_PW_with_pericopes.xml` | 21–28 | 384 | 28 | Espinha dorsal (*target*) |
| Marcos | `NIV_Mark_PW_with_pericopes.xml` | 11–16 | 241 | 25 | Secundária |
| Lucas | `NIV_Luke_PW_with_pericopes.xml` | 19–24 | 244 | 20 | Secundária |
| João | `NIV_John_PW_with_pericopes.xml` | 12–20 | 310 | 18 | Secundária |
| | **Total** | | **1.179** | **91** | 28 base + **63 secundárias** |

Formato esperado por `src/infrastructure/adapters/xml/xml_parser_adapter.py`:

```xml
<bible translation="NIV" book="Matthew">
  <copyright>Scripture quotations taken from the Holy Bible, New International Version...</copyright>
  <chapter number="21">
    <pericope title="Christ's Entry into Jerusalem"
              start_chapter="21" start_verse="1"
              end_chapter="21" end_verse="11" />
    <verse number="1">As they approached Jerusalem and came to Bethphage...</verse>
  </chapter>
</bible>
```

O parser localiza todos os `//pericope`, coleta os `<verse>` no intervalo e monta uma `Pericope` com ID determinístico `{evangelho}-{cap_ini}-{v_ini}-{cap_fim}-{v_fim}` (ex.: `matthew-21-1-21-11`). **Esse ID é a chave usada em toda a pipeline e em toda a avaliação.** O texto de uma perícope é a concatenação dos seus versículos com espaço simples.

As perícopes precisam estar **pré-delimitadas** no XML — o sistema não segmenta eventos por conta própria.

---

## Referências de avaliação

| Arquivo (`data/golden_samples/`) | Conteúdo | Usado em |
| :-- | :-- | :-- |
| `Golden_Sample.txt` | 84.379 caracteres, 141 linhas, 16.246 palavras (20.207 tokens de conteúdo do `roberta-large`) | ROUGE-1/2/L, BERTScore |
| `aschmann_timeline.json` | 66 IDs de perícopes ordenados (Mt 28, Jo 17, Lc 12, Mc 9) | Kendall's τ |
| `ChronologyOfTheFourGospels-changes from 2021-04-15.pdf` | Harmonia publicada: uma linha por evento, com as referências nos quatro evangelhos | Fonte da cronologia acima |
| `aschmann_harmony.json` | Harmonia extraída do PDF por script | Concordância de fusão |

### Proveniência da cronologia

A cronologia de referência usada pelo Kendall's τ deriva da harmonia dos evangelhos de **Rick Aschmann**:

> Aschmann, R. P. *Chronology of the Four Gospels (Harmony of the Gospels)*.
> `https://aschmann.net/BibleChronology/ChronologyOfTheFourGospels.pdf`
> Última atualização: 16-nov-2021.

```bibtex
@misc{aschmann2021chronology,
  author = {Aschmann, Richard P.},
  title  = {Chronology of the Four Gospels (Harmony of the Gospels)},
  year   = {2021},
  note   = {Last updated 16 Nov 2021},
  url    = {https://aschmann.net/BibleChronology/ChronologyOfTheFourGospels.pdf}
}
```

Aschmann tem granularidade **mais fina** que as perícopes deste corpus: a linha "The Triumphal Entry" é Mt 21:8-9, enquanto a perícope `matthew-21-1-21-11` cobre três linhas da harmonia.

---

## Instalação

**Pré-requisitos:** Python 3.10+, chave da API da OpenAI (GPT-4o), conta Langfuse (os três agentes que usam LLM instanciam `CallbackHandler()` **no construtor** — sem as variáveis a execução falha ao iniciar) e token do Hugging Face com acesso a `google/embeddinggemma-300m` (modelo *gated*). Reserve ~3 GB de disco para os modelos.

```bash
git clone https://github.com/afcc2000/TCC-Agentic-document-consolidation.git
cd TCC-Agentic-document-consolidation
python -m venv .venv
source .venv/bin/activate      # Linux/macOS
.venv\Scripts\activate         # Windows
pip install -r requirements.txt
cp .env.sample .env
```

| Variável | Obrigatória | Para quê |
| :-- | :-: | :-- |
| `OPENAI_API_KEY` | ✅ | GPT-4o nos Agentes 1, 2 e 4 |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_HOST` | ✅ | `CallbackHandler` no construtor dos agentes |
| `HF_TOKEN` | ⚠️ | Download do `embeddinggemma-300m`. Sem ele o *embedder* cai **silenciosamente** no *fallback* OpenAI |
| `ANTHROPIC_API_KEY` / `GOOGLE_API_KEY` | ❌ | Não são acionadas por `run_pipeline.py` |

---

## Reproduzindo o experimento

### 1. Executar a pipeline

```bash
python src/application/agents/run_pipeline.py
```

> Execute **como script**, da raiz do repositório. `python -m src.application.agents.run_pipeline` falha com `ModuleNotFoundError: No module named 'comparison_methods'`: `agent_1_anchoring.py` importa o *embedder* de `experiments/`, e é o próprio `run_pipeline.py` que insere esse diretório no `sys.path`.

Saída com **versionamento automático** — o script varre `pipeline_results_v*.json`, acha o maior N e grava em N+1:

- `data/results/pipeline/pipeline_results_v{N}.json` — estado completo: *matches* por perícope, *buffer* de novos eventos, linha do tempo final, metadados de fluência
- `data/results/pipeline/fluent_narrative_v{N}.txt` — a narrativa final

Como V1–V6 já estão versionados, sua execução gravará em **v7**.

**Custo de referência** (execução V6 monitorada via Langfuse, 26/01/2026, 19h54–22h47): ≈2h53min, ≈230.257 tokens, USD 1,07. A maior parte do tempo é *embedding*: não há cache, e com `use_combined_score=True` são 4 *forward passes* por par candidato — ≈7.056 no total.

### 2. Verificar a cobertura

```bash
python scripts/verify_completeness.py v6
```

### 3. Avaliar

```bash
python scripts/bertscore_longdoc.py --self-test   # valida a implementação
python scripts/bertscore_longdoc.py               # BERTScore P/R/F1 por sistema
python scripts/evaluate_everything_final.py       # ROUGE + BERTScore + Kendall's τ
```

Saídas: `data/results/evaluation/bertscore_longdoc.json` e `docs/final_evaluation_report.md`.

### 4. Concordância de fusão

Métrica adicional, ausente do artigo — mede as decisões `MATCH`/`NEW_EVENT` do Agente 1 contra a harmonia de Aschmann.

```bash
python scripts/aschmann_harmony.py --check   # extrai a harmonia do PDF e audita o parsing
python scripts/fusion_agreement.py           # precisão/recall de fusão da v6
```

O primeiro gera `data/golden_samples/aschmann_harmony.json` e só roda uma vez (requer `pypdf`). O segundo gera `docs/fusion_agreement_report.md`.

---

## Notas de método

### BERTScore sobre documentos integrais

O BERTScore é um casamento guloso por similaridade de cosseno entre os *embeddings* contextuais dos tokens do candidato e os da referência. A métrica não impõe limite de tamanho — quem impõe é a janela do *encoder*, de 512 tokens no `roberta-large`. Os artefatos deste projeto vão de 2,5 mil a 42 mil tokens e o *golden sample* tem 20.207.

Rodar o pacote `bert_score` nos *defaults* avaliaria **510 tokens de cada documento** (2,5% do *golden sample*), e a fração avaliada variaria com o tamanho do arquivo — comparação desigual por construção. **Os valores publicados não vêm dos *defaults*.** `scripts/bertscore_longdoc.py` estende o cálculo ao documento inteiro sem alterar a definição da métrica: tokeniza o documento completo, codifica em janelas **não sobrepostas** de 510 tokens (cada uma delimitada por `<s>`/`</s>`), extrai a camada 17, descarta as posições dos tokens especiais internos e aplica o casamento guloso sobre a matriz completa.

```
precision = média_{t ∈ cand} máx_{s ∈ ref}  cos(t, s)
recall    = média_{s ∈ ref}  máx_{t ∈ cand} cos(t, s)
f1        = 2·p·r / (p + r)
```

Sem IDF e sem reescalonamento por *baseline*. Os `<s>`/`</s>` das bordas seguem alvos válidos do casamento mas recebem peso 0 na média, reproduzindo o comportamento da implementação de referência com `idf=False`.

A equivalência é verificável com `--self-test`, que roda sobre pares curtos — cabem inteiros na janela, onde as duas implementações devem coincidir.

*Limitação assumida:* janelas não sobrepostas cortam o contexto nas fronteiras. O efeito é pequeno (duas fronteiras a cada 510 tokens) e não favorece nenhum sistema.

### Kendall's τ

Calculado sobre a **interseção** entre os IDs da linha do tempo candidata e os da referência (`calculate_kendall`). Versões que produzem menos eventos comparam menos eventos: a V1 comparou 11, a V3 comparou 49, a V6 comparou 66. Cite sempre τ junto da contagem de eventos comuns.

### Concordância de fusão

Duas perícopes devem ser fundidas quando a harmonia de Aschmann coloca parte de ambas na mesma linha de evento. Só contam as referências `plain`: as marcadas `paren` ("ocorre em outro lugar, informa o evento sem narrá-lo") e `bracket` ("provavelmente evento distinto ou ensino repetido") são, na notação de Aschmann, o oposto de um paralelo.

O mapeamento é por **sobreposição de intervalos**, porque Aschmann é mais granular que as perícopes; não há fechamento transitivo. A pipeline só forma pares (Mateus, secundária), então o gabarito é restringido à mesma forma. Um par só é julgado quando ambas as perícopes aparecem na harmonia — na prática ela cobre **91/91**, e não há par não julgável.

`scripts/aschmann_harmony.py` recupera a posição *x* de cada glifo via `visitor_text` do `pypdf` e atribui a coluna pela **geometria da página**: no texto linearizado, um capítulo "12" poderia ser Marcos ou João. O módulo traz um conjunto de linhas de controle conferidas à mão (`--check`).

---

## Resultados

Discussão e interpretação estão no artigo. Reproduzidos aqui apenas para conferência da replicação.

### Pipeline V1–V6 vs. *golden sample*

| Versão | Kendall τ | p | Eventos comuns | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| V1 | 0,2360 | 2,47e-01 | 11 | 0,5310 | 0,4357 | 0,3324 | 0,9086 |
| V2 | 0,5315 | 1,84e-02 | 9 | 0,5379 | 0,4278 | 0,3388 | 0,9053 |
| V3 | **0,6696** | 1,66e-15 | 49 | 0,6319 | 0,5694 | 0,4249 | 0,9369 |
| V4 | 0,5823 | 4,78e-12 | 66 | 0,7633 | 0,7268 | 0,4674 | 0,9415 |
| V5 | 0,5529 | 7,49e-11 | 65 | 0,7635 | 0,7358 | 0,4740 | **0,9438** |
| **V6** | 0,5571 | 3,76e-11 | 66 | **0,7785** | **0,7496** | **0,4903** | 0,9379 |

### V6 vs. LLMs em regime *zero-shot*

| Sistema | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore P | BERTScore R | BERTScore F1 | Tokens |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| **Pipeline V6** | **0,7785** | **0,7496** | **0,4903** | 0,9326 | **0,9432** | **0,9379** | 31.019 |
| ChatGPT-5.2 Pro | 0,7482 | 0,4585 | 0,4765 | 0,9063 | 0,8962 | 0,9013 | 16.167 |
| Gemini 3 Pro | 0,2818 | 0,2065 | 0,2120 | 0,9182 | 0,8626 | 0,8896 | 3.704 |
| ChatGPT-4o | 0,1921 | 0,1386 | 0,1414 | 0,9070 | 0,8534 | 0,8794 | 2.563 |
| Copilot GPT-5.2 | 0,6351 | 0,3156 | 0,3324 | 0,8609 | 0,8791 | 0,8699 | 15.770 |
| *(golden sample)* | — | — | — | — | — | — | *20.207* |

A precisão do BERTScore é estável em todas as versões (0,9310–0,9366); o ganho de V1 para V6 está no *recall* (0,8837 → 0,9432). O ROUGE-1 *recall* da V6 é 0,9945 e a precisão 0,6395 — a V6 produz 25.392 tokens contra 16.328 da referência.

### Cobertura do corpus (V6)

| | |
| :-- | --: |
| Perícopes de Mateus processadas | 28 |
| Perícopes secundárias no corpus | 63 |
| Registros de `MATCH` | 40 |
| Perícopes secundárias distintas consolidadas | 37 |
| Perícopes secundárias promovidas a `NEW_EVENT` | 38 |
| **Cobertura do corpus secundário** | **63/63 = 100%** |
| Eventos na linha do tempo (IDs únicos) | 66 |

Os 40 registros de `MATCH` excedem as 37 perícopes distintas porque 3 candidatas casaram com mais de uma perícope de Mateus.

### Concordância de fusão do Agente 1 (V6)

Métrica ausente do artigo. Detalhes em `docs/fusion_agreement_report.md`.

| Nível par (Mateus, secundária) | |
| :-- | --: |
| Pares no gabarito / produzidos | 76 / 40 |
| TP · FP · FN | 38 · 2 · 38 |
| **Precisão** | **0,9500** |
| **Recall** | **0,5000** |
| **F1** | **0,6552** |

Por fonte: Marcos *recall* 0,6129 · Lucas 0,4815 · **João 0,3333**. No nível perícope, das 59 secundárias que a harmonia funde com Mateus a pipeline fundiu 37 (*recall* 0,6271).

O perfil é **precisão alta, *recall* baixo**: quando o Agente 1 decide fundir, quase sempre acerta; deixa de fundir metade dos paralelos que a harmonia reconhece. O *recall* de João, metade do de Marcos, quantifica o "viés de João" observado na avaliação qualitativa.

---

## Armadilhas de replicação

1. ***Fallback* silencioso de *embeddings*.** Se `torch`/`transformers` não carregarem, ou se o download do `embeddinggemma-300m` falhar (é *gated*), `gemma_local_embedder.py` passa a usar `OpenAIEmbeddings(model="text-embedding-3-small")` **sem interromper a execução e sem registrar a troca em nenhum artefato**. São espaços vetoriais diferentes e as decisões de ancoragem mudam. Confirme no *stdout* a linha `Modelo e tokenizer carregados com sucesso.` antes de considerar a execução válida.

2. **O `.env` do *embedder* não é o da raiz.** `gemma_local_embedder.py` procura `experiments/.env`. Na execução normal isso é inofensivo, porque `run_pipeline.py` chama `load_dotenv()` na raiz antes de importar o módulo. Mas rodando o *embedder* isoladamente você precisa de um `.env` em `experiments/` ou das variáveis no *shell*.

3. **Variabilidade entre execuções.** Ainda que `temperature=0.0`, o GPT-4o não é determinístico e o alias `gpt-4o` aponta para *snapshots* que mudam. Os artefatos `v6` são a execução de referência; reexecuções produzem contagens e métricas diferentes. Para mais estabilidade, fixe um *snapshot* explícito (ex.: `gpt-4o-2024-08-06`) em `OpenAILLMProvider` (`run_pipeline.py:53`).

4. **O prompt do Agente 4 mudou depois dos artefatos.** Ver a nota na seção do [Agente 4](#agente-4--fluência-e-coesão).

5. **Dependências da avaliação.** `evaluate_everything_final.py` precisa de `scipy` e `rouge_score`; o BERTScore precisa de `torch`/`transformers`. Sem `torch`, `bertscore_longdoc` não importa e a coluna de BERTScore do relatório sai `N/A` — **não regenere o relatório sem essas dependências**, ou perde os valores publicados. `scripts/aschmann_harmony.py` precisa de `pypdf`.

6. **Ambiente não fixado.** `requirements.txt` é um *freeze* completo, mas não há *lockfile* nem imagem. Instale-o num *venv* limpo antes de comparar números.

---

## Estrutura do repositório

```
├── data/
│   ├── raw/                          # Corpus: 4 XML (NIV, Semana Santa, com perícopes)
│   ├── golden_samples/               # Referências + harmonia de Aschmann (PDF e JSON)
│   ├── LLM_samples/                  # Saídas dos baselines em regime zero-shot
│   └── results/
│       ├── pipeline/                 # V1–V6: pipeline_results_v*.json + fluent_narrative_v*.txt
│       └── evaluation/               # bertscore_longdoc.json, fusion_agreement.json
│
├── src/
│   ├── application/
│   │   ├── agents/
│   │   │   ├── run_pipeline.py            # ★ A execução do artigo: grafo, nós, agentes
│   │   │   ├── agent_1_anchoring.py       # Agente 1 — ancoragem
│   │   │   ├── agent_2_consolidation.py   # Agente 2 — consolidação
│   │   │   ├── agent_4_simple.py          # Agente 3 — organizador determinístico
│   │   │   ├── agent_5_fluency.py         # Agente 4 — fluência
│   │   │   └── base_agent.py              # validar → processar → validar
│   │   ├── dto/                      # Contratos entre agentes
│   │   └── ports/                    # Interfaces (ILLMProvider, IXMLParser, ILogger)
│   ├── domain/                       # Entidades, value objects, serviços
│   └── infrastructure/               # Parser XML, serviço de ancoragem
│
├── experiments/comparison_methods/   # TF-IDF, Levenshtein/Jaccard e embeddings Gemma
├── scripts/
│   ├── evaluate_everything_final.py  # ROUGE + BERTScore + Kendall's τ
│   ├── bertscore_longdoc.py          # BERTScore de documentos longos (+ self-test)
│   ├── aschmann_harmony.py           # Harmonia de Aschmann: PDF → JSON
│   ├── fusion_agreement.py           # Precisão/recall de fusão do Agente 1
│   └── verify_completeness.py        # Verificação de cobertura
└── docs/
    ├── architecture/adr/             # Decisões de projeto dos Agentes 1 e 2
    ├── experiments/                  # Log de experimentos e otimização do Agente 1
    ├── pipeline_evolution.md         # Trajetória V1–V6
    ├── final_evaluation_report.md    # Saída de evaluate_everything_final.py
    └── fusion_agreement_report.md    # Saída de fusion_agreement.py
```

Uma versão anterior do projeto trazia um desenho hexagonal completo (injeção de dependência, repositórios, casos de uso, agente revisor, adaptador Gemini). Como nada disso é acionado pela execução do artigo, foi removido do artefato publicado; permanece no histórico do Git.

---

## Citação

```bibtex
@inproceedings{cunha2026agentic,
  title     = {Agentic Multi-Document Summarization with Anchoring and
               Consolidation of Parallel Events: An Experiment with the Four Gospels},
  booktitle = {Anais do XX Workshop-Escola sobre Agentes, Ambientes e Aplicações},
  author    = {Cunha, Andr{\'e} Felipe and Sena, Carlos and Barbosa, Jacson Rodrigues},
  year      = {2026}
}
```

Trabalho relacionado do mesmo autor:

```bibtex
@inproceedings{cunha2025semana,
  title     = {Semana da Paix{\~a}o Unificada: PLN e ancoragem temporal na
               harmoniza{\c c}{\~a}o dos evangelhos},
  author    = {Cunha, Andr{\'e} Felipe},
  booktitle = {Anais do IV Congresso Brasileiro de Humanismo Solid{\'a}rio na Ci{\^e}ncia},
  year      = {2025}
}
```

**Autor:** André Felipe Cunha — concepção, implementação e avaliação.

---

## Licença

Código sob licença **MIT** — ver [`LICENSE`](LICENSE). © 2026 André Felipe Cunha.

O corpus textual usa a *New International Version* (NIV), © 1973, 1978, 1984, 2011 Biblica, Inc., empregada **sob permissão para fins de pesquisa acadêmica**. Os arquivos em `data/raw/` preservam a nota de *copyright* original no elemento `<copyright>`.
