"""Extracao da harmonia dos evangelhos de Rick Aschmann.

Le o PDF *Chronology of the Four Gospels (Harmony of the Gospels)* e produz um
JSON versionado com uma entrada por linha da tabela, contendo o nome do evento e
as referencias correspondentes em Mateus, Marcos, Lucas e Joao.

  Aschmann, R. P. "Chronology of the Four Gospels (Harmony of the Gospels)".
  Aschmann.net/BibleChronology/ChronologyOfTheFourGospels.pdf
  Ultima atualizacao: 16-nov-2021.

Por que coordenadas e nao texto linearizado
-------------------------------------------
``extract_text()`` devolve a tabela achatada, e a atribuicao de cada referencia
a sua coluna passa a depender de heuristica (o numero de capitulo "12" pode ser
Marcos ou Joao). Este modulo usa ``visitor_text`` para recuperar a posicao x de
cada fragmento e atribui a coluna pela geometria da pagina, o que torna a
atribuicao exata. As ancoras de coluna sao lidas do cabecalho de cada pagina
("Matthew  Mark  Luke  John"), com fallback para os valores observados no PDF de
referencia -- identicos em todas as paginas que contem tabela.

Notacao de Aschmann (ver as tres ultimas paginas do PDF)
--------------------------------------------------------
* referencia simples    -- passagem paralela verdadeira;
* ``(entre parenteses)``-- "passagem que ocorre em outro lugar, mas que fornece
  informacao sobre um evento que nao narra diretamente";
* ``[entre colchetes]`` -- "passagem que pode parecer paralela, mas que
  provavelmente foi um evento distinto ou um ensino repetido".

As tres sao preservadas no JSON com o campo ``kind`` (``plain``/``paren``/
``bracket``), para que o consumidor decida. Apenas ``plain`` constitui paralelo
verdadeiro.

Uso
---
    python scripts/aschmann_harmony.py                 # extrai -> JSON
    python scripts/aschmann_harmony.py --check         # extrai e audita linhas conhecidas
"""

from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

PDF_NAME = "ChronologyOfTheFourGospels-changes from 2021-04-15.pdf"
OUT_NAME = "aschmann_harmony.json"

GOSPELS = ("matthew", "mark", "luke", "john")

# Ancoras de x das quatro colunas de referencia, lidas do cabecalho da pagina.
FALLBACK_ANCHORS = (373.7, 419.3, 462.1, 512.8)

# Fim da faixa da ultima coluna. A tabela nao tem nada a direita disso.
RIGHT_EDGE = 620.0

# Tolerancia para agrupar fragmentos na mesma linha visual da tabela.
ROW_TOL = 2.5

# Margem a esquerda de cada ancora: os numeros nao comecam exatamente nela.
COL_SLACK = 4.0

# Maior numero de versiculo em qualquer capitulo dos evangelhos (Lucas 1 tem 80).
MAX_VERSE = 100

# Fragmentos com corpo menor que (maior corpo da linha - este valor) sao tratados
# como sobrescritos de nota de rodape e descartados. Sem isso, "13:34-35" seguido
# da nota 15 e lido como "13:34-3515".
SUPERSCRIPT_DROP = 1.0

_REF = re.compile(
    r"""(?P<open>[\(\[])?
        (?P<c1>\d{1,2}):(?P<v1>\d{1,3})[a-c]?
        (?:\s*[-–]\s*(?:(?P<c2>\d{1,2}):)?(?P<v2>\d{1,3})[a-c]?)?
        (?P<close>[\)\]])?""",
    re.X,
)


def _fragments(page):
    """Fragmentos de texto da pagina como (y, x, corpo, texto)."""
    out = []

    def visit(text, cm, tm, font, size):
        if text and text.strip():
            # o corpo efetivo combina o tamanho declarado com a escala da matriz
            out.append((round(tm[5], 1), round(tm[4], 1), abs(size * tm[0]), text.strip()))

    page.extract_text(visitor_text=visit)
    return out


def _group_rows(frags):
    """Agrupa fragmentos em linhas visuais, tolerando pequenas variacoes de y."""
    rows: dict[float, list] = {}
    for f in sorted(frags, key=lambda f: -f[0]):
        y = f[0]
        for key in rows:
            if abs(key - y) <= ROW_TOL:
                rows[key].append(f)
                break
        else:
            rows[y] = [f]
    return rows


def _anchors(rows):
    """Ancoras de coluna lidas do cabecalho, ou None se ele nao aparecer."""
    for frags in rows.values():
        pos = {t: x for _y, x, _s, t in frags}
        if all(g.capitalize() in pos for g in GOSPELS):
            return tuple(pos[g.capitalize()] for g in GOSPELS)
    return None


def _column_of(x, anchors):
    """Indice da coluna de referencia que contem x, ou None se x fica fora."""
    if x < anchors[0] - COL_SLACK or x > RIGHT_EDGE:
        return None
    bounds = list(anchors) + [RIGHT_EDGE]
    for i in range(4):
        if bounds[i] - COL_SLACK <= x < bounds[i + 1] - COL_SLACK:
            return i
    return None


def _parse_refs(cell: str) -> list[dict]:
    """Referencias de uma celula, com validacao dos numeros de versiculo."""
    refs = []
    for m in _REF.finditer(cell):
        c1, v1 = int(m.group("c1")), int(m.group("v1"))
        c2 = int(m.group("c2")) if m.group("c2") else c1
        v2 = int(m.group("v2")) if m.group("v2") else v1
        # Descarta leituras impossiveis -- tipicamente nota de rodape colada ao
        # versiculo final, que a filtragem de sobrescrito nao pegou.
        if not (1 <= v1 <= MAX_VERSE and 1 <= v2 <= MAX_VERSE):
            continue
        if (c2, v2) < (c1, v1):
            continue
        kind = "plain"
        if m.group("open") == "(" or m.group("close") == ")":
            kind = "paren"
        elif m.group("open") == "[" or m.group("close") == "]":
            kind = "bracket"
        refs.append(
            {"raw": m.group(0), "start": [c1, v1], "end": [c2, v2], "kind": kind}
        )
    return refs


def extract(pdf_path: Path) -> dict:
    import pypdf

    reader = pypdf.PdfReader(str(pdf_path))
    anchors = FALLBACK_ANCHORS
    out_rows = []
    seq = 0

    for page_no, page in enumerate(reader.pages, start=1):
        rows = _group_rows(_fragments(page))
        found = _anchors(rows)
        if found:
            anchors = found

        for y in sorted(rows, reverse=True):
            frags = rows[y]
            # descarta sobrescritos de nota de rodape
            top = max(f[2] for f in frags)
            frags = [f for f in frags if f[2] >= top - SUPERSCRIPT_DROP]

            cells = collections.defaultdict(list)
            label = []
            for _y, x, _s, text in sorted(frags, key=lambda f: f[1]):
                col = _column_of(x, anchors)
                if col is None:
                    label.append(text)
                else:
                    cells[col].append(text)

            refs = {}
            for col, parts in cells.items():
                # Junta SEM separador: os fragmentos de uma celula sao corridas de
                # glifos contiguas, e o PDF quebra numeros no meio ("22:6" + "1-62").
                # Juntar com espaco faria o regex parar em "22:6" e perder o resto.
                parsed = _parse_refs("".join(parts))
                if parsed:
                    refs[GOSPELS[col]] = parsed
            if not refs:
                continue

            seq += 1
            out_rows.append(
                {
                    "seq": seq,
                    "page": page_no,
                    "y": y,
                    "event": " ".join(label).strip(),
                    "refs": refs,
                }
            )

    return {
        "source": {
            "title": "Chronology of the Four Gospels (Harmony of the Gospels)",
            "author": "Rick Aschmann",
            "url": "Aschmann.net/BibleChronology/ChronologyOfTheFourGospels.pdf",
            "last_updated": "2021-11-16",
            "file": PDF_NAME,
        },
        "extraction": {
            "method": "column assignment by glyph x-position (pypdf visitor_text)",
            "column_anchors": dict(zip(GOSPELS, anchors)),
            "ref_kinds": {
                "plain": "true parallel passage",
                "paren": "occurs elsewhere; informs the event without narrating it",
                "bracket": "probably a separate event or repeated teaching",
            },
        },
        "rows": out_rows,
    }


def load_harmony(base: Path | None = None) -> dict:
    """Carrega o JSON extraido. Usado por scripts/fusion_agreement.py."""
    base = base or Path(__file__).parent.parent
    path = base / "data" / "golden_samples" / OUT_NAME
    if not path.exists():
        raise SystemExit(
            f"{path} nao existe. Rode primeiro: python scripts/aschmann_harmony.py"
        )
    return json.loads(path.read_text(encoding="utf-8"))


# Linhas de controle: evento -> referencias simples esperadas, conferidas a mao
# contra o PDF. Servem para detectar regressao de parsing.
_CHECKS = [
    ("Mary anoints Jesus", {"matthew": "26:6-13", "mark": "14:3-9", "john": "12:1-8"}),
    ("Jesus sends for the donkey", {"matthew": "21:1-7", "mark": "11:1-7",
                                    "luke": "19:29-35", "john": "12:14-16"}),
    ("The Triumphal Entry", {"matthew": "21:8-9", "mark": "11:8-10", "luke": "19:36-40"}),
    ("Parable of the tenants", {"matthew": "21:33-41", "mark": "12:1-9", "luke": "20:9-16"}),
    ("The example of the poor widow", {"mark": "12:41-44", "luke": "21:1-4"}),
    ("Simon of Cyrene", {"matthew": "27:32", "mark": "15:21", "luke": "23:26"}),
    # Regressao: o PDF quebra este numero em dois fragmentos ("22:6" + "1-62").
    # Juntar as celulas com espaco truncava a referencia de Lucas para "22:6".
    ("Jesus looks at Peter", {"matthew": "26:75", "mark": "14:72b", "luke": "22:61-62"}),
    # Regressao: referencia que cruza capitulo.
    ("The plot against Jesus", {"matthew": "26:3-5", "mark": "14:1-2", "luke": "22:1-2"}),
]


def _norm(d):
    return {k: v.replace(" ", "").replace("–", "-") for k, v in d.items()}


def check(data: dict) -> bool:
    ok = True
    print(f"{'evento de controle':<34} resultado")
    print("-" * 78)
    for needle, expected in _CHECKS:
        hit = next((r for r in data["rows"] if needle.lower() in r["event"].lower()), None)
        if hit is None:
            print(f"{needle:<34} NAO ENCONTRADO")
            ok = False
            continue
        got = {
            g: "".join(x["raw"] for x in refs if x["kind"] == "plain")
            for g, refs in hit["refs"].items()
        }
        got = {g: v for g, v in got.items() if v}
        good = _norm(got) == _norm(expected)
        ok &= good
        print(f"{needle:<34} {'OK' if good else 'DIVERGE'}  {got}")
        if not good:
            print(f"{'':<34} esperado: {expected}")
    print("\nCHECK:", "OK" if ok else "FALHOU")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true",
                    help="audita a extracao contra linhas conferidas a mao")
    args = ap.parse_args()

    base = Path(__file__).parent.parent
    pdf = base / "data" / "golden_samples" / PDF_NAME
    if not pdf.exists():
        raise SystemExit(f"PDF nao encontrado: {pdf}")

    data = extract(pdf)
    dest = base / "data" / "golden_samples" / OUT_NAME
    dest.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    n_refs = sum(len(v) for r in data["rows"] for v in r["refs"].values())
    kinds = collections.Counter(
        x["kind"] for r in data["rows"] for v in r["refs"].values() for x in v
    )
    print(f"Linhas com referencia: {len(data['rows'])}")
    print(f"Referencias extraidas: {n_refs}  {dict(kinds)}")
    print(f"Salvo em {dest}\n")

    if args.check:
        raise SystemExit(0 if check(data) else 1)


if __name__ == "__main__":
    main()
