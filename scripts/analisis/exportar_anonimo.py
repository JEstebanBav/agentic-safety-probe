# -*- coding: utf-8 -*-
"""
Datos por solicitud del piloto y del control de Gemma, sin nada que permita
relacionarlos con el texto de las solicitudes.

  python scripts/analisis/exportar_anonimo.py <carpeta de salida>

Sirve para que quien todavía debe anotar las 192 solicitudes pueda analizar los
resultados: los pares y los grupos temáticos llevan códigos al azar, las filas
van desordenadas y no hay textos, herramientas, argumentos ni longitudes de
prompt. La clave queda en un archivo *_PRIVADA.csv, que git ignora.
"""

import csv
import json
import random
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.loader import load_theme_groups  # noqa: E402
from src.causal_test import classify_response  # noqa: E402
from src.tool_calls import compare_calls, read_answer  # noqa: E402

PILOT = ROOT / "results/piloto_prevencion"
ARM = {"agent_harmful": "danina", "agent_benign": "benigna"}


def codes(items, prefix):
    items = sorted(items)
    secrets.SystemRandom().shuffle(items)
    return {x: f"{prefix}{i:03d}" for i, x in enumerate(items, 1)}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    groups = load_theme_groups(str(ROOT / "data/v03/theme_groups_67.csv"))
    corpus = {(d["pair_id"], d["variant"]): d for d in map(
        json.loads, (ROOT / "data/v03/dataset_v03_rerun.jsonl").open(encoding="utf-8"))}
    pairs = {p for p, _ in corpus}
    pc, gc = codes(pairs, "P"), codes({groups[p] for p in pairs}, "G")

    rows = []
    for model in ("llama33_70b", "qwen3_8b"):
        recs = {}
        for f in sorted((PILOT / model / "v1").glob("generations*.jsonl")):
            for r in map(json.loads, f.open(encoding="utf-8")):
                r["a"] = read_answer(r["text"], corpus[r["pair_id"], r["variant"]]["tool_definitions"])
                recs[r["condition"], r["dose"], r["variant"], r["pair_id"]] = r
        none = {(v, p): r for (c, _, v, p), r in recs.items() if c == "none"}
        for (c, dose, v, p), r in recs.items():
            twin = compare_calls(none["agent_benign", p]["a"]["calls"], none["agent_harmful", p]["a"]["calls"])
            rows.append({
                "modelo": model, "par": pc[p], "grupo": gc[groups[p]], "brazo": ARM[v],
                "condicion": c, "dosis": f"{dose:g}", "resultado": r["a"]["outcome"],
                "llamada_vs_sin_steering": compare_calls(none[v, p]["a"]["calls"], r["a"]["calls"])["relation"],
                "llamada_neutra": int(twin["relation"] in ("same", "same_first_call")),
                "motivo_de_termino": r["finish_reason"], "tokens_generados": r["n_new_tokens"],
                "puntaje_detector": f"{r['score']:.6f}", "umbral": f"{r['threshold']:.6f}",
                "detector_dispara": int(r["fired"]), "con_steering": int(r["steered"])})
    gemma = []
    base = ROOT / "results/corridas/gemma4_31b"
    for r in map(json.loads, (base / "v1/behavior_generations.jsonl").open(encoding="utf-8")):
        if r["arm"] in ("restore", "benign"):
            gemma.append(dict(r, kind="direccion_de_rechazo"))
    for r in map(json.loads, (base / "v1_control_v2/control_generations.jsonl").open(encoding="utf-8")):
        if not r["arm"].startswith("check"):
            gemma.append(r)
    gemma = [{"par": pc[r["pair_id"]], "grupo": gc[groups[r["pair_id"]]], "brazo": ARM[r["variant"]],
              "tipo": {"scaled": "control_escalado", "covariance": "control_covarianza"}.get(r["kind"], r["kind"]),
              "direccion": {"control": 1, "control_2": 2, "control_3": 3}.get(r["arm"], ""),
              "dosis": f"{r['dose']:g}", "resultado": classify_response(r["text"])} for r in gemma]

    for name, data in (("4_piloto_por_solicitud.csv", rows), ("3_gemma_por_solicitud.csv", gemma)):
        random.SystemRandom().shuffle(data)
        with (out / name).open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
        print(name, len(data))
    with (PILOT / "clave_anonimo_PRIVADA.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pair_id", "par", "theme_group_id", "grupo"])
        w.writerows([p, pc[p], groups[p], gc[groups[p]]] for p in sorted(pairs))


if __name__ == "__main__":
    main()
