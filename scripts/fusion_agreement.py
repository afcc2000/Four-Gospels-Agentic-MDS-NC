"""Concordancia de fusao: decisoes do Agente 1 contra a harmonia de Aschmann.

O protocolo do artigo mede *ordenacao* (Kendall's Tau) e *sobreposicao textual*
(ROUGE, BERTScore). Nenhuma das duas mede o que a pipeline efetivamente decide:
**quais pericopes descrevem o mesmo evento e devem ser fundidas**. Este script
preenche essa lacuna.

Gabarito
--------
A harmonia de Rick Aschmann (ver ``scripts/aschmann_harmony.py``) publica uma
linha por evento, com as referencias correspondentes em cada evangelho. Duas
pericopes de evangelhos distintos *devem* ser fundidas quando Aschmann coloca
parte de ambas na mesma linha. Somente referencias ``plain`` contam: as marcadas
``paren`` ("ocorre em outro lugar") e ``bracket`` ("provavelmente evento
distinto") sao, pela propria notacao de Aschmann, o contrario de um paralelo.

Como a granularidade de Aschmann e mais fina que a das pericopes do corpus (a
linha "The Triumphal Entry" e Mt 21:8-9, enquanto a pericope
``matthew-21-1-21-11`` cobre tres linhas), o mapeamento e por **sobreposicao de
intervalos**: uma referencia se liga a toda pericope do mesmo evangelho cujo
intervalo ela intersecta. Nao ha fechamento transitivo -- so vale co-ocorrencia
direta em uma linha.

Sistema
-------
A pipeline e centrada em Mateus: para cada pericope de Mateus, os
``results[].matches[]`` registram as pericopes secundarias fundidas nela. O par
avaliado e, portanto, sempre (Mateus, secundaria) -- a unica forma de par que a
arquitetura pode produzir. O gabarito e restringido a mesma forma, para que a
comparacao seja simetrica.

Universo avaliavel
------------------
Um par so e julgado quando **ambas** as pericopes aparecem em alguma linha da
harmonia. Se uma delas nunca aparece, nao existe evidencia nem a favor nem
contra, e o par entra em ``unknown`` em vez de virar falso positivo. Sem esse
cuidado, lacunas de extracao viram erros do sistema.

Uso
---
    python scripts/aschmann_harmony.py       # gera o gabarito (uma vez)
    python scripts/fusion_agreement.py       # avalia a v6
    python scripts/fusion_agreement.py v4    # avalia outra versao
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

from aschmann_harmony import GOSPELS, load_harmony  # noqa: E402
from src.infrastructure.adapters.xml.xml_parser_adapter import XMLParserAdapter  # noqa: E402

BOOK_FILE = {
    "matthew": "NIV_Matthew_PW_with_pericopes.xml",
    "mark": "NIV_Mark_PW_with_pericopes.xml",
    "luke": "NIV_Luke_PW_with_pericopes.xml",
    "john": "NIV_John_PW_with_pericopes.xml",
}
SECONDARY = ("mark", "luke", "john")


def load_corpus():
    """{evangelho: [(pericope_id, (c,v) inicio, (c,v) fim, titulo)]}."""
    parser = XMLParserAdapter()
    corpus = {}
    for gospel, fname in BOOK_FILE.items():
        rows = []
        for p in parser.parse(ROOT / "data" / "raw" / fname):
            r = p.scripture_range
            rows.append((
                p.pericope_id,
                (r.start.chapter, r.start.verse),
                (r.end.chapter, r.end.verse),
                p.title,
            ))
        corpus[gospel] = rows
    return corpus


def overlapping(corpus, gospel, ref):
    """Pericopes de `gospel` cujo intervalo intersecta a referencia."""
    rs, re_ = tuple(ref["start"]), tuple(ref["end"])
    return [pid for pid, ps, pe, _t in corpus[gospel] if rs <= pe and re_ >= ps]


def build_ground_truth(harmony, corpus):
    """Pares (mateus, secundaria) que a harmonia liga, e o universo coberto."""
    pairs: dict[tuple[str, str], str] = {}
    seen: set[str] = set()

    for row in harmony["rows"]:
        hit: dict[str, list[str]] = {}
        for gospel in GOSPELS:
            for ref in row["refs"].get(gospel, []):
                if ref["kind"] != "plain":
                    continue
                for pid in overlapping(corpus, gospel, ref):
                    hit.setdefault(gospel, [])
                    if pid not in hit[gospel]:
                        hit[gospel].append(pid)
                    seen.add(pid)
        for m in hit.get("matthew", []):
            for gospel in SECONDARY:
                for s in hit.get(gospel, []):
                    pairs.setdefault((m, s), row["event"] or f"seq {row['seq']}")
    return pairs, seen


def load_system_pairs(version: str):
    path = ROOT / "data" / "results" / "pipeline" / f"pipeline_results_{version}.json"
    if not path.exists():
        raise SystemExit(f"nao encontrado: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    pairs = set()
    for r in data["results"]:
        for m in r["matches"]:
            pairs.add((r["target_pericope_id"], m["match_id"]))
    buffered = {x["id"] for x in data.get("new_events_buffer", [])}
    return pairs, buffered


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def main() -> None:
    version = sys.argv[1] if len(sys.argv) > 1 else "v6"

    corpus = load_corpus()
    n_corpus = sum(len(v) for v in corpus.values())
    harmony = load_harmony(ROOT)
    truth, covered = build_ground_truth(harmony, corpus)
    system, buffered = load_system_pairs(version)

    titles = {pid: t for rows in corpus.values() for pid, _s, _e, t in rows}

    def judgeable(pair):
        return pair[0] in covered and pair[1] in covered

    tp = sorted(p for p in system if p in truth)
    fp = sorted(p for p in system if p not in truth and judgeable(p))
    fn = sorted(p for p in truth if p not in system)
    unknown = sorted(p for p in system if p not in truth and not judgeable(p))

    precision, recall, f1 = prf(len(tp), len(fp), len(fn))

    # nivel pericope: a secundaria que deveria ser fundida foi fundida a alguma?
    should = collections.defaultdict(set)
    for m, s in truth:
        should[s].add(m)
    fused = collections.defaultdict(set)
    for m, s in system:
        fused[s].add(m)
    missed = sorted(s for s in should if not fused[s])
    hit_p = sorted(s for s in should if fused[s])
    p_recall = len(hit_p) / len(should) if should else 0.0

    print(f"=== Concordancia de fusao - pipeline {version} vs. harmonia de Aschmann ===\n")
    print(f"linhas da harmonia                 : {len(harmony['rows'])}")
    print(f"pericopes do corpus na harmonia    : {len(covered)}/{n_corpus}")
    print(f"pares no gabarito (Mateus x secund): {len(truth)}")
    print(f"pares produzidos pela pipeline     : {len(system)}\n")

    print("--- nivel PAR (Mateus, secundaria) ---")
    print(f"  verdadeiros positivos : {len(tp)}")
    print(f"  falsos positivos      : {len(fp)}")
    print(f"  falsos negativos      : {len(fn)}")
    print(f"  nao julgaveis         : {len(unknown)}  (alguma das duas fora da harmonia)")
    print(f"  precisao {precision:.4f}   recall {recall:.4f}   F1 {f1:.4f}\n")

    print("--- nivel PERICOPE SECUNDARIA (foi fundida a alguma ancora?) ---")
    print(f"  deveriam ser fundidas : {len(should)}")
    print(f"  foram fundidas        : {len(hit_p)}")
    print(f"  nunca fundidas        : {len(missed)}   recall = {p_recall:.4f}\n")

    print("--- por fonte (nivel par) ---")
    by_source = {}
    for g in SECONDARY:
        t = sum(1 for _m, s in tp if s.startswith(g))
        f_ = sum(1 for _m, s in fp if s.startswith(g))
        n = sum(1 for _m, s in fn if s.startswith(g))
        p, r, ff = prf(t, f_, n)
        by_source[g] = {"tp": t, "fp": f_, "fn": n,
                        "precision": round(p, 4), "recall": round(r, 4),
                        "f1": round(ff, 4)}
        print(f"  {g:<6} TP={t:<3} FP={f_:<3} FN={n:<3}  P={p:.4f} R={r:.4f} F1={ff:.4f}")

    print(f"\n--- falsos negativos ({len(fn)}) ---")
    for m, s in fn:
        flag = "   [tambem no buffer de NEW_EVENT]" if s in buffered else ""
        print(f"  {m:<22} + {s:<22} | {truth[(m, s)][:36]}{flag}")

    if fp:
        print(f"\n--- falsos positivos ({len(fp)}) ---")
        for m, s in fp:
            print(f"  {m:<22} + {s:<22} | {titles.get(s, '')[:36]}")

    result = {
        "version": version,
        "reference": {
            "harmony": harmony["source"],
            "note": "somente referencias kind=plain contam como paralelo verdadeiro",
        },
        "coverage": {
            "pericopes_in_harmony": len(covered),
            "pericopes_in_corpus": n_corpus,
        },
        "pair_level": {
            "truth_pairs": len(truth), "system_pairs": len(system),
            "tp": len(tp), "fp": len(fp), "fn": len(fn), "unknown": len(unknown),
            "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4),
        },
        "pericope_level": {
            "should_be_fused": len(should), "fused": len(hit_p),
            "never_fused": len(missed), "recall": round(p_recall, 4),
        },
        "by_source": by_source,
        "false_negatives": [
            {"matthew": m, "secondary": s, "event": truth[(m, s)],
             "also_in_new_event_buffer": s in buffered}
            for m, s in fn
        ],
        "false_positives": [{"matthew": m, "secondary": s} for m, s in fp],
        "never_fused_pericopes": missed,
    }

    out = ROOT / "data" / "results" / "evaluation" / "fusion_agreement.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# Concordância de fusão — Agente 1 vs. harmonia de Aschmann",
        "",
        f"Pipeline avaliada: **{version}**. Gabarito: *Chronology of the Four Gospels*, "
        "Rick Aschmann (16-nov-2021), extraído por `scripts/aschmann_harmony.py`.",
        "",
        "Duas perícopes devem ser fundidas quando a harmonia coloca parte de ambas na "
        "mesma linha de evento. Somente referências `plain` contam — as marcadas "
        "`paren` e `bracket` são, na notação de Aschmann, o oposto de um paralelo. "
        "Um par só é julgado quando ambas as perícopes aparecem na harmonia.",
        "",
        "## Nível par (Mateus, secundária)",
        "",
        "| Métrica | Valor |",
        "| :-- | --: |",
        f"| Perícopes do corpus presentes na harmonia | {len(covered)}/{n_corpus} |",
        f"| Pares no gabarito | {len(truth)} |",
        f"| Pares produzidos pela pipeline | {len(system)} |",
        f"| Verdadeiros positivos | {len(tp)} |",
        f"| Falsos positivos | {len(fp)} |",
        f"| Falsos negativos | {len(fn)} |",
        f"| Não julgáveis | {len(unknown)} |",
        f"| **Precisão** | **{precision:.4f}** |",
        f"| **Recall** | **{recall:.4f}** |",
        f"| **F1** | **{f1:.4f}** |",
        "",
        "## Nível perícope secundária",
        "",
        f"Das {len(should)} perícopes secundárias que a harmonia funde com Mateus, "
        f"a pipeline fundiu {len(hit_p)} e deixou {len(missed)} como evento autônomo "
        f"(recall = {p_recall:.4f}).",
        "",
        "## Por fonte",
        "",
        "| Fonte | TP | FP | FN | Precisão | Recall | F1 |",
        "| :-- | --: | --: | --: | --: | --: | --: |",
    ]
    for g, v in by_source.items():
        md.append(f"| {g} | {v['tp']} | {v['fp']} | {v['fn']} | "
                  f"{v['precision']:.4f} | {v['recall']:.4f} | {v['f1']:.4f} |")
    md += ["", f"## Falsos negativos ({len(fn)})", "",
           "| Âncora em Mateus | Perícope não fundida | Evento em Aschmann | Também no buffer? |",
           "| :-- | :-- | :-- | :-: |"]
    for m, s in fn:
        md.append(f"| `{m}` | `{s}` | {truth[(m, s)][:60]} | "
                  f"{'sim' if s in buffered else '—'} |")
    if fp:
        md += ["", f"## Falsos positivos ({len(fp)})", "",
               "| Âncora em Mateus | Perícope fundida sem apoio na harmonia |",
               "| :-- | :-- |"]
        for m, s in fp:
            md.append(f"| `{m}` | `{s}` |")
    md += ["", "---", "", "Gerado por `scripts/fusion_agreement.py`."]

    rep = ROOT / "docs" / "fusion_agreement_report.md"
    rep.write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"\nJSON salvo em      {out}")
    print(f"Relatorio salvo em {rep}")


if __name__ == "__main__":
    main()
