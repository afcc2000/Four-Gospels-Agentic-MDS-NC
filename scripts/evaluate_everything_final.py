import os
import json
import glob
import sys
from pathlib import Path
import pandas as pd
from scipy.stats import kendalltau

# Attempt imports for metrics
try:
    from rouge_score import rouge_scorer
    ROUGE_AVAILABLE = True
except ImportError:
    ROUGE_AVAILABLE = False
    print("Warning: rouge_score not installed.")

# BERTScore sobre os documentos integrais (janelas de 510 tokens).
try:
    from bertscore_longdoc import bertscore_longdoc, embed_document
    BERTSCORE_AVAILABLE = True
except ImportError as e:
    BERTSCORE_AVAILABLE = False
    print(f"Warning: bertscore_longdoc indisponivel ({e}).")

def load_json(filepath):
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        # Antes um `except:` nu: qualquer falha virava "N/A" na tabela, sem rastro.
        print(f"[WARN] nao foi possivel ler {filepath}: {e}")
        return None

def normalize_timeline_ids(timeline_data):
    ids = []
    if isinstance(timeline_data, list):
        for item in timeline_data:
            eid = item.get('target_pericope_id') or item.get('id')
            if eid: ids.append(eid)
    return ids

def calculate_kendall(candidate_ids, reference_ids):
    candidate_set = set(candidate_ids)
    reference_set = set(reference_ids)
    common = candidate_set.intersection(reference_set)
    count = len(common)
    
    if count < 2:
        return None, count

    cand_ranked = [x for x in candidate_ids if x in common]
    ref_ranked = [x for x in reference_ids if x in common]
    ref_map = {item: i for i, item in enumerate(ref_ranked)}
    
    cand_ranks = list(range(len(cand_ranked)))
    ref_ranks_mapped = [ref_map[item] for item in cand_ranked]
    
    tau, p_val = kendalltau(cand_ranks, ref_ranks_mapped)
    return (tau, p_val), count

def calculate_rouge(scorer, ref_text, cand_text):
    if not ROUGE_AVAILABLE: return {}
    scores = scorer.score(ref_text, cand_text)
    return {
        "rouge1": scores['rouge1'].fmeasure,
        "rouge2": scores['rouge2'].fmeasure,
        "rougeL": scores['rougeL'].fmeasure
    }

_REF_CACHE = {}


def calculate_bertscore(ref_text, cand_text):
    """BERTScore F1 sobre os documentos integrais.

    Os embeddings da referencia sao reaproveitados entre candidatos: codificar o
    golden sample uma vez por candidato dominaria o custo total.
    """
    if not BERTSCORE_AVAILABLE:
        return None
    try:
        if ref_text not in _REF_CACHE:
            _REF_CACHE[ref_text] = embed_document(ref_text)
        result = bertscore_longdoc(cand_text, ref_text, ref_cache=_REF_CACHE[ref_text])
        return result["f1"]
    except Exception as e:
        # Nao devolve a string "Error" para uma coluna numerica: sinaliza ausencia.
        print(f"[WARN] BERTScore falhou: {e}")
        return None

def main():
    base_dir = Path(__file__).parent.parent
    output_dir = base_dir / "data" / "results" / "pipeline"
    golden_json_path = base_dir / "data" / "golden_samples" / "aschmann_timeline.json"
    golden_txt_path = base_dir / "data" / "golden_samples" / "Golden_Sample.txt"
    llm_dir = base_dir / "data" / "LLM_samples"
    
    report_path = base_dir / "docs" / "final_evaluation_report.md"

    # Load Golden Data
    golden_ids = load_json(golden_json_path) or []
    # Abortar em vez de seguir com golden_text vazio: sem a referencia todos os
    # ROUGE sairiam 0.0 e o relatorio pareceria valido.
    try:
        with open(golden_txt_path, 'r', encoding='utf-8') as f:
            golden_text = f.read()
    except OSError as e:
        raise SystemExit(f"golden sample ilegivel ({golden_txt_path}): {e}")
    if not golden_text.strip():
        raise SystemExit(f"golden sample vazio: {golden_txt_path}")

    # Init Scorer (no stemmer for speed)
    scorer = None
    if ROUGE_AVAILABLE:
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=False)

    results = []

    # ---------------------------------------------------------
    # 1. Pipeline Versions
    # ---------------------------------------------------------
    print("Evaluating Pipeline Versions...")
    # Find all result JSONs
    json_files = sorted(glob.glob(str(output_dir / "pipeline_results_*.json")))
    
    for jf in json_files:
        version = os.path.basename(jf).replace("pipeline_results_", "").replace(".json", "")
        narrative_path = output_dir / f"fluent_narrative_{version}.txt"

        # Kendall
        kt_score = "N/A"
        kt_p = "N/A"
        kt_common = 0
        
        jdata = load_json(jf)
        if jdata and 'final_timeline' in jdata:
            c_ids = normalize_timeline_ids(jdata['final_timeline'])
            k_res, k_cnt = calculate_kendall(c_ids, golden_ids)
            kt_common = k_cnt
            if k_res:
                kt_score = f"{k_res[0]:.4f}"
                kt_p = f"{k_res[1]:.2e}"
        
        # Text Metrics
        r1, r2, rl = "N/A", "N/A", "N/A"
        bs = "N/A"
        
        if narrative_path.exists():
            print(f"  Processing text for {version}...", end='\r')
            try:
                with open(narrative_path, 'r', encoding='utf-8') as f:
                    cand_text = f.read()
                
                if cand_text.strip():
                    # ROUGE
                    if scorer:
                        r_scores = calculate_rouge(scorer, golden_text, cand_text)
                        r1 = f"{r_scores['rouge1']:.4f}"
                        r2 = f"{r_scores['rouge2']:.4f}"
                        rl = f"{r_scores['rougeL']:.4f}"
                    
                    # BERTScore
                    b_val = calculate_bertscore(golden_text, cand_text)
                    if isinstance(b_val, float):
                        bs = f"{b_val:.4f}"
                    elif b_val:
                        bs = str(b_val)
            except Exception as e:
                print(f"Error reading {narrative_path}: {e}")

        results.append({
            "Type": "Pipeline",
            "Name": version,
            "Kendall Tau": kt_score,
            "P-Value": kt_p,
            "Common Events": kt_common,
            "ROUGE-1": r1,
            "ROUGE-2": r2,
            "ROUGE-L": rl,
            "BERTScore": bs
        })
    print("\nPipeline evaluation done.")

    # ---------------------------------------------------------
    # 2. LLM Samples
    # ---------------------------------------------------------
    print("Evaluating LLM Samples...")
    llm_files = sorted(glob.glob(str(llm_dir / "*")))
    for lf in llm_files:
        if os.path.isdir(lf): continue # Skip dirs like Copilot_thinking if it is one
        
        name = os.path.basename(lf).replace(".txt", "")
        print(f"  Processing {name}...", end='\r')
        
        r1, r2, rl = "N/A", "N/A", "N/A"
        bs = "N/A"
        
        try:
            with open(lf, 'r', encoding='utf-8') as f:
                cand_text = f.read()
            
            if cand_text.strip():
                 # ROUGE
                if scorer:
                    r_scores = calculate_rouge(scorer, golden_text, cand_text)
                    r1 = f"{r_scores['rouge1']:.4f}"
                    r2 = f"{r_scores['rouge2']:.4f}"
                    rl = f"{r_scores['rougeL']:.4f}"
                
                # BERTScore
                b_val = calculate_bertscore(golden_text, cand_text)
                if isinstance(b_val, float):
                    bs = f"{b_val:.4f}"
                elif b_val:
                    bs = str(b_val)
        except OSError as e:
            print(f"[WARN] nao foi possivel ler o baseline {lf}: {e}")

        results.append({
            "Type": "LLM Sample",
            "Name": name,
            "Kendall Tau": "N/A",
            "P-Value": "N/A",
            "Common Events": "N/A",
            "ROUGE-1": r1,
            "ROUGE-2": r2,
            "ROUGE-L": rl,
            "BERTScore": bs
        })
    print("\nLLM evaluation done.")

    # ---------------------------------------------------------
    # 3. Generate Report
    # ---------------------------------------------------------
    df = pd.DataFrame(results)
    
    # Reorder columns
    cols = ["Type", "Name", "Kendall Tau", "P-Value", "ROUGE-1", "ROUGE-2", "ROUGE-L", "BERTScore"]
    df = df[cols]
    
    # Manually format Markdown Table (avoid tabulate dependency)
    header = cols
    rows = df.values.tolist()
    
    md_lines = []
    # Header
    md_lines.append("| " + " | ".join(header) + " |")
    # Separator
    md_lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    # Rows
    for row in rows:
        row_str = [str(x) for x in row]
        md_lines.append("| " + " | ".join(row_str) + " |")
    
    md_table = "\n".join(md_lines)
    
    report_content = f"""# Final Comprehensive Evaluation Report

## Overview
This report consolidates evaluation metrics for all Pipeline versions and LLM Samples.

### Metrics
*   **Kendall's Tau**: Measures temporal coherence (order similarity) vs the reference timeline.
*   **ROUGE (1/2/L)**: Measures textual n-gram overlap vs Golden Sample.
*   **BERTScore**: Measures semantic similarity (contextual embeddings) vs Golden Sample,
    computed over the full documents via 510-token windows (`bertscore_longdoc.py`).

## Results Summary

{md_table}

## Detailed Observations

### Pipeline Performance
*   **Temporal**: Check 'Kendall Tau' column. Higher is better (range -1 to 1).
*   **Textual**: Check ROUGE and BERTScore. Higher is better (range 0 to 1).

### LLM Benchmarks
*   LLM samples are evaluated purely on textual similarity as they do not produce structured event logs for temporal analysis.
*   BERTScore precision/recall per system, which explains the ranking, is in
    `data/results/evaluation/bertscore_longdoc.json`.

Generated by: `evaluate_everything_final.py`
"""
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    print(f"Report saved to {report_path}")

if __name__ == "__main__":
    main()
