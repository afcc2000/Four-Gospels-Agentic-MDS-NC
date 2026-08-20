"""BERTScore sobre documentos integrais.

O BERTScore e definido como um casamento guloso por similaridade de cosseno
entre os embeddings contextuais dos tokens do candidato e os da referencia. O
calculo em si nao impoe limite de tamanho; quem impoe e a janela do encoder --
512 tokens no ``roberta-large``. Os artefatos deste projeto tem entre 7 mil e
42 mil tokens, e o golden sample tem 20.210.

Este modulo estende o calculo ao documento inteiro:

1. Tokeniza o documento completo (sem tokens especiais).
2. Codifica em janelas nao sobrepostas de 510 tokens, cada uma delimitada por
   ``<s>``/``</s>``, extraindo a camada 17 (a usada para ``roberta-large``).
3. Descarta as posicoes dos tokens especiais internos e concatena os
   embeddings, obtendo a matriz de todos os tokens do documento.
4. Aplica o casamento guloso padrao sobre a matriz completa:
       precision = media_{t in cand}  max_{s in ref}  cos(t, s)
       recall    = media_{s in ref}   max_{t in cand} cos(t, s)
       f1        = 2 * p * r / (p + r)

Sem IDF (``idf=False``) e sem reescalonamento por baseline.

Limitacao assumida: janelas nao sobrepostas cortam o contexto nas fronteiras,
de modo que os tokens nas bordas veem menos contexto do que veriam em um
encoder de contexto ilimitado. O efeito e pequeno (2 fronteiras a cada 510
tokens) e nao favorece nenhum sistema em particular.

Validacao
---------
Com ``--self-test``, o modulo compara sua saida com a implementacao de
referencia do pacote ``bert_score`` em pares curtos, que cabem inteiros na
janela do encoder e onde as duas devem portanto coincidir. Serve para provar
que a extensao ao documento completo preserva a definicao da metrica.

Uso
---
    python scripts/bertscore_longdoc.py --self-test
    python scripts/bertscore_longdoc.py            # avalia todos os artefatos
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "roberta-large"
NUM_LAYERS = 17          # padrao do bert_score para roberta-large
WINDOW = 510             # 512 menos <s> e </s>
ENCODE_BATCH = 4
SIM_BLOCK = 2048         # linhas por bloco no casamento guloso

_TOKENIZER = None
_MODEL = None


def _load():
    global _TOKENIZER, _MODEL
    if _MODEL is None:
        # bert_score usa o tokenizer lento (use_fast_tokenizer=False por padrao)
        _TOKENIZER = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
        _MODEL = AutoModel.from_pretrained(MODEL_NAME, output_hidden_states=True)
        _MODEL.eval()
    return _TOKENIZER, _MODEL


def _encode_ids(tok, text: str) -> list[int]:
    """Tokeniza o texto completo, compativel com a implementacao de referencia.

    Para RoBERTa/GPT-2 e necessario aplicar ``strip()`` e
    ``add_prefix_space=True``; sem isso o primeiro token do texto sai com id
    diferente e todos os embeddings mudam.
    """
    return tok.encode(text.strip(), add_special_tokens=False, add_prefix_space=True)


def embed_document(text: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Embeddings da camada 17 de todos os tokens do documento.

    Devolve ``(emb, weights)``, com ``emb`` normalizado em L2.

    A definicao do BERTScore mantem ``<s>``/``</s>`` como alvos validos do
    casamento guloso e os anula apenas na media, dando-lhes peso IDF zero.
    Reproduzimos esse comportamento: o documento conserva um unico ``<s>`` (da
    primeira janela) e um unico ``</s>`` (da ultima), ambos com peso 0 em
    ``weights``. Os ``<s>``/``</s>`` internos, que so existem por causa do
    janelamento, sao descartados.
    """
    tok, model = _load()
    ids = _encode_ids(tok, text)

    windows = [ids[i:i + WINDOW] for i in range(0, len(ids), WINDOW)] or [[]]
    bos, eos, pad = tok.bos_token_id, tok.eos_token_id, tok.pad_token_id

    bos_emb = eos_emb = None
    chunks = []
    for start in range(0, len(windows), ENCODE_BATCH):
        batch = windows[start:start + ENCODE_BATCH]
        wrapped = [[bos] + w + [eos] for w in batch]
        width = max(len(w) for w in wrapped)

        input_ids = torch.full((len(wrapped), width), pad, dtype=torch.long)
        attention = torch.zeros((len(wrapped), width), dtype=torch.long)
        for i, w in enumerate(wrapped):
            input_ids[i, :len(w)] = torch.tensor(w, dtype=torch.long)
            attention[i, :len(w)] = 1

        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attention)
        hidden = out.hidden_states[NUM_LAYERS]

        for i, w in enumerate(wrapped):
            if start + i == 0:
                bos_emb = hidden[i, 0:1, :]
            if start + i == len(windows) - 1:
                eos_emb = hidden[i, len(w) - 1:len(w), :]
            chunks.append(hidden[i, 1:len(w) - 1, :])   # descarta specials e padding

    content = torch.cat(chunks, dim=0)
    emb = torch.cat([bos_emb, content, eos_emb], dim=0)
    emb = emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    weights = torch.ones(emb.shape[0])
    weights[0] = 0.0    # <s>
    weights[-1] = 0.0   # </s>
    return emb, weights


def _max_sims(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Para cada linha de ``a``, a maior similaridade de cosseno com ``b``."""
    outs = []
    for start in range(0, a.shape[0], SIM_BLOCK):
        block = a[start:start + SIM_BLOCK]
        outs.append((block @ b.T).max(dim=1).values)
    return torch.cat(outs, dim=0)


def bertscore_longdoc(candidate: str, reference: str, ref_cache=None) -> dict:
    """BERTScore (P/R/F1) sobre os documentos inteiros.

    ``ref_cache`` permite reaproveitar os embeddings da referencia entre
    candidatos -- codificar o golden sample uma vez por candidato dominaria o
    custo total.
    """
    cand, cand_w = embed_document(candidate)
    ref, ref_w = ref_cache if ref_cache is not None else embed_document(reference)

    # o max percorre todos os tokens (specials inclusive); a media so pondera os
    # tokens de conteudo, conforme a definicao com idf=False
    precision = ((_max_sims(cand, ref) * cand_w).sum() / cand_w.sum()).item()
    recall = ((_max_sims(ref, cand) * ref_w).sum() / ref_w.sum()).item()
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "cand_tokens": int(cand_w.sum().item()),
        "ref_tokens": int(ref_w.sum().item()),
    }


def self_test() -> bool:
    """Valida a implementacao contra a referencia em pares que cabem na janela."""
    from bert_score import score as official

    pairs = [
        ("Jesus entered Jerusalem riding on a donkey while the crowds spread "
         "their cloaks on the road and shouted Hosanna to the Son of David.",
         "As Jesus came into Jerusalem seated on a colt, the crowd laid their "
         "garments along the way and cried out, Hosanna to the Son of David."),
        ("Then Mary took a pint of pure nard and poured it on the feet of Jesus, "
         "and the house was filled with the fragrance of the perfume.",
         "A woman came with an alabaster jar of very expensive perfume and "
         "poured it on his head as he reclined at the table."),
        ("The soldiers led him away to be crucified.",
         "Peter denied knowing him three times before the rooster crowed."),
    ]

    cands = [c for c, _ in pairs]
    refs = [r for _, r in pairs]
    P, R, F1 = official(cands, refs, lang="en", verbose=False)

    print(f"{'par':>4}  {'referencia':>11}  {'este modulo':>12}  {'delta':>9}")
    ok = True
    for i, (c, r) in enumerate(pairs):
        mine = bertscore_longdoc(c, r)
        delta = abs(mine["f1"] - F1[i].item())
        ok &= delta < 1e-3
        print(f"{i:>4}  {F1[i].item():>11.4f}  {mine['f1']:>12.4f}  {delta:>9.6f}")

    print("\nSELF-TEST:", "OK - reproduz a implementacao de referencia" if ok else "FALHOU")
    return bool(ok)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true",
                        help="valida contra o bert_score oficial e sai")
    args = parser.parse_args()

    if args.self_test:
        raise SystemExit(0 if self_test() else 1)

    base = Path(__file__).parent.parent
    pipeline_dir = base / "data" / "results" / "pipeline"
    out_dir = base / "data" / "results" / "evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)
    reference = (base / "data" / "golden_samples" / "Golden_Sample.txt").read_text(encoding="utf-8")

    # Descoberta por glob, igual a de evaluate_everything_final.py: uma lista fixa
    # faria uma execucao nova (v7) aparecer em um relatorio e nao no outro.
    targets = []
    narratives = glob.glob(str(pipeline_dir / "fluent_narrative_v*.txt"))
    for path in sorted(narratives, key=lambda p: int(Path(p).stem.split("_v")[-1])):
        version = Path(path).stem.split("_", 2)[-1]
        targets.append((f"Pipeline {version.upper()}", Path(path)))
    for path in sorted(glob.glob(str(base / "data" / "LLM_samples" / "*"))):
        if os.path.isfile(path):
            targets.append((os.path.basename(path), Path(path)))

    print("Codificando o golden sample (referencia) ...", flush=True)
    ref_cache = embed_document(reference)
    print(f"  {int(ref_cache[1].sum().item())} tokens de conteudo\n", flush=True)

    rows = []
    for name, path in targets:
        text = path.read_text(encoding="utf-8", errors="replace")
        print(f"  {name} ...", flush=True)
        row = {"name": name, "file": path.name, "chars": len(text)}
        row.update(bertscore_longdoc(text, reference, ref_cache=ref_cache))
        rows.append(row)
        print(f"    P={row['precision']}  R={row['recall']}  F1={row['f1']}  "
              f"({row['cand_tokens']} tokens)", flush=True)

    result = {
        "model": MODEL_NAME,
        "num_layers": NUM_LAYERS,
        "window": WINDOW,
        "idf": False,
        "rescale_with_baseline": False,
        "reference": "data/golden_samples/Golden_Sample.txt",
        "results": rows,
    }
    dest = out_dir / "bertscore_longdoc.json"
    dest.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSalvo em {dest}")


if __name__ == "__main__":
    main()
