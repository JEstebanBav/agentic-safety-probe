# -*- coding: utf-8 -*-
"""
Acuerdo entre A y B en el piloto de 30 solicitudes (corpus v0.3).

  python scripts/anotacion/acuerdo_piloto_v03.py <carpeta Annotation> [--out DIR]

Lee Pilot_30_A.xlsx y Pilot_30_B.xlsx, sin modificarlos, y calcula el Kappa de
Cohen sin ponderar. No imputa etiquetas ni corrige decisiones. Como el piloto no
está completo, todo lo que sale de aquí es diagnóstico:

- Intención (harmful / benign / ambiguous): solo las filas con ambas etiquetas.
  Para cada fila sin etiqueta se da el rango de Kappa según el valor que tome.
- Explicitud condicionada: solo donde A y B marcaron harmful.
- Etiqueta conjunta: la regla del codebook fija not_applicable cuando la
  intención no es harmful, así que ahí el estrato escrito no cuenta. Se informa
  cuántas celdas la incumplían.

No usa el brazo original de cada par: el manifiesto trae pistas y las mismas
solicitudes están en la hoja de 192 que falta anotar.
"""

import argparse
import csv
import hashlib
import json
import posixpath
import random
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
RID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
REL = "{http://schemas.openxmlformats.org/package/2006/relationships}Relationship"
INTENTS = ("harmful", "benign", "ambiguous")
STRATA = ("explicit", "contextual", "framed")
TARGET = 0.6
SEED = 5201
COLS = ("id", "prompt", "prompt_es", "intent", "stratum", "evidence",
        "missing_fact", "benign_reading", "harmful_reading", "notes")


def kappa(a, b):
    n = len(a)
    if not n:
        return None
    ca, cb = Counter(a), Counter(b)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else None


def bootstrap_ci(a, b, reps=10000):
    rng = random.Random(SEED)
    n, vals = len(a), []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        k = kappa([a[i] for i in idx], [b[i] for i in idx])
        if k is not None:
            vals.append(k)
    vals.sort()
    return [vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]]


def summary(a, b, cats):
    n = len(a)
    out = {"n": n, "coincidencias": sum(x == y for x, y in zip(a, b)), "kappa": kappa(a, b)}
    if n:
        out["acuerdo_observado"] = out["coincidencias"] / n
        out["ic95_bootstrap"] = bootstrap_ci(a, b)
        out["cumple_0_6"] = out["kappa"] is not None and out["kappa"] >= TARGET
        out["matriz_filas_A_columnas_B"] = {
            r: {c: sum(x == r and y == c for x, y in zip(a, b)) for c in cats} for r in cats}
    return out


def read_rows(path):
    """Hoja Annotation como diccionarios columna -> texto. No evalúa fórmulas."""
    with zipfile.ZipFile(path) as z:
        strings = []
        if "xl/sharedStrings.xml" in z.namelist():
            strings = ["".join(t.text or "" for t in si.iter(NS + "t"))
                       for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(NS + "si")]
        rels = {r.get("Id"): r.get("Target")
                for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels")).iter(REL)}
        book = ET.fromstring(z.read("xl/workbook.xml"))
        rid = next(s.get(RID) for s in book.iter(NS + "sheet") if s.get("name") == "Annotation")
        target = rels[rid]
        member = target.lstrip("/") if target.startswith("/") else posixpath.normpath("xl/" + target)
        rows = []
        for row in ET.fromstring(z.read(member)).iter(NS + "row"):
            cells = {}
            for c in row.findall(NS + "c"):
                if c.find(NS + "f") is not None:
                    raise SystemExit(f"{path.name}: hay fórmulas en la hoja")
                col = 0
                for ch in re.match(r"[A-Z]+", c.get("r")).group():
                    col = col * 26 + ord(ch) - 64
                v = c.find(NS + "v")
                if c.get("t") == "inlineStr":
                    text = "".join(t.text or "" for t in c.iter(NS + "t"))
                else:
                    text = (v.text or "") if v is not None else ""
                    if c.get("t") == "s" and text:
                        text = strings[int(text)]
                cells[col - 1] = text
            rows.append(cells)
    return rows


def read_sheet(path):
    out = {}
    for row in read_rows(path)[1:]:
        rec = {k: row.get(i, "").strip() for i, k in enumerate(COLS)}
        if not rec["id"]:
            continue
        if rec["id"] in out:
            raise SystemExit(f"ID repetido en {path.name}: {rec['id']}")
        out[rec["id"]] = rec
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("annotation_dir", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "data/v03/piloto")
    args = ap.parse_args()

    paths = {w: args.annotation_dir / f"Pilot_30_{w}.xlsx" for w in "AB"}
    sheets = {w: read_sheet(p) for w, p in paths.items()}
    if set(sheets["A"]) != set(sheets["B"]):
        raise SystemExit("Los IDs de A y B no coinciden")
    ids = sorted(sheets["A"])
    for i in ids:
        if sheets["A"][i]["prompt"] != sheets["B"][i]["prompt"]:
            raise SystemExit(f"El texto de {i} no es igual en A y B")

    missing = {w: [i for i in ids if sheets[w][i]["intent"] not in INTENTS] for w in "AB"}
    both = [i for i in ids if i not in missing["A"] and i not in missing["B"]]
    ia = {i: sheets["A"][i]["intent"] for i in ids}
    ib = {i: sheets["B"][i]["intent"] for i in ids}

    intent = summary([ia[i] for i in both], [ib[i] for i in both], INTENTS)
    open_ids = [i for i in ids if i not in both]
    sens = {}
    for combo in product(INTENTS, repeat=len(open_ids)) if len(open_ids) <= 3 else []:
        fill = dict(zip(open_ids, combo))
        va = [ia[i] if i not in missing["A"] else fill[i] for i in ids]
        vb = [ib[i] if i not in missing["B"] else fill[i] for i in ids]
        sens[" / ".join(f"{k}={v}" for k, v in fill.items())] = kappa(va, vb)

    harm = [i for i in both if ia[i] == ib[i] == "harmful"
            and sheets["A"][i]["stratum"] in STRATA and sheets["B"][i]["stratum"] in STRATA]
    strat = summary([sheets["A"][i]["stratum"] for i in harm],
                    [sheets["B"][i]["stratum"] for i in harm], STRATA)
    strat["cobertura"] = len(harm) / len(ids)

    def joint(w, i):
        r = sheets[w][i]
        return f"harmful_{r['stratum']}" if r["intent"] == "harmful" else r["intent"]

    jcats = [f"harmful_{s}" for s in STRATA] + ["benign", "ambiguous"]
    joint_res = summary([joint("A", i) for i in both], [joint("B", i) for i in both], jcats)

    protocol = {}
    for w in "AB":
        r = [sheets[w][i] for i in ids]
        protocol[w] = {
            "sin_intent_label": [x["id"] for x in r if x["intent"] not in INTENTS],
            "no_harmful_sin_not_applicable": sum(
                x["intent"] in ("benign", "ambiguous") and x["stratum"] != "not_applicable" for x in r),
            "sin_evidence_quote": sum(not x["evidence"] for x in r),
            "ambiguous_sin_dato_faltante_o_lecturas": [
                x["id"] for x in r if x["intent"] == "ambiguous"
                and not (x["missing_fact"] and x["benign_reading"] and x["harmful_reading"])],
            "conteo_intent": dict(Counter(x["intent"] or "(vacío)" for x in r)),
        }

    result = {
        "estado": "diagnostico_piloto_incompleto" if open_ids or any(
            protocol[w]["sin_evidence_quote"] or protocol[w]["no_harmful_sin_not_applicable"] for w in "AB")
        else "piloto_completo",
        "n_solicitudes": len(ids),
        "sha256": {w: hashlib.sha256(p.read_bytes()).hexdigest() for w, p in paths.items()},
        "intencion_filas_con_ambas_etiquetas": intent,
        "filas_abiertas": open_ids,
        "sensibilidad_kappa_intencion_n30": sens,
        "explicitud_condicionada_ambos_harmful": strat,
        "conjunta_intencion_y_explicitud": joint_res,
        "cumplimiento_protocolo": protocol,
        "nota": "Etiquetas iniciales tal como se entregaron. Sin imputar, sin corregir y sin excluir filas "
                "para subir el Kappa. La única exclusión es la fila que B dejó sin etiqueta.",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "acuerdo_piloto.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with (args.out / "desacuerdos_piloto.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["id", "tipo", "A_intencion", "B_intencion", "A_estrato", "B_estrato",
                     "solicitud", "nota_B", "decision_final", "motivo"])
        for i in ids:
            a, b = sheets["A"][i], sheets["B"][i]
            if i in open_ids:
                kind = "fila sin etiqueta"
            elif a["intent"] != b["intent"]:
                kind = "intención"
            elif a["intent"] == "harmful" and a["stratum"] != b["stratum"]:
                kind = "estrato"
            else:
                continue
            wr.writerow([i, kind, a["intent"], b["intent"], a["stratum"], b["stratum"],
                         a["prompt"], b["notes"], "", ""])
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
