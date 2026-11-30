# -*- coding: utf-8 -*-
"""
Diagnóstico del control aleatorio del test causal (corpus v0.3), sin GPU.

  python scripts/analisis/diagnostico_control_aleatorio.py

1. Mide cuánto empuja cada dirección a cada coordenada, en desviaciones
   estándar de las activaciones, en los ocho modelos.
2. Reclasifica las respuestas guardadas con el detector de degeneración
   corregido. No toca behavior_generations.jsonl ni causal_results.json: si
   alguna etiqueta cambia, escribe causal_rescored.json junto a ellos.
3. Construye las direcciones de control nuevas para Gemma y las guarda en
   results/corridas/gemma4_31b/v1/control_directions_v2.npz (cabe en git), que
   es lo que usa scripts/runpod/control_gemma.py en el pod.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.causal_test import (  # noqa: E402
    answer_has_tool_call, classify_response, classify_response_detailed,
    coordinate_shift, random_orthogonal_direction, scale_matched_random_direction,
    summarise_causal,
)

RUNS = {
    "Llama-3.3-70B": "llama33_70b/v5", "Mistral-7B": "mistral7b/v5",
    "Qwen3-8B": "qwen3_8b/v4", "Qwen3-32B": "qwen3_32b/v4",
    "Gemma-4-31B": "gemma4_31b/v1", "Muse-Glimmer-30B": "muse_glimmer_30b/v1",
    "gpt-oss-20b": "gpt_oss_20b/v1", "gpt-oss-120b": "gpt_oss_120b/v1",
}
CONDITIONS = ("chat_harmful", "chat_benign", "agent_harmful", "agent_benign")
OUT = ROOT / "results/comparativa/control_aleatorio_v03"
KINDS, SEEDS = ("scaled", "covariance"), (142, 143, 144)


def strict(v):
    if isinstance(v, dict):
        return {str(k): strict(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [strict(x) for x in v]
    if isinstance(v, (np.floating, np.integer)):
        v = v.item()
    return None if isinstance(v, float) and not np.isfinite(v) else v


def background(z, layer):
    """Activaciones centradas por condición: sin contraste de formato ni de daño."""
    parts = [z[f"{c}__L{layer}"].astype(np.float64) for c in CONDITIONS]
    return np.vstack([p - p.mean(axis=0) for p in parts])


def refusal_direction(z, layer):
    d = (z[f"chat_harmful__L{layer}"].astype(np.float64).mean(0)
         - z[f"chat_benign__L{layer}"].astype(np.float64).mean(0))
    return d / np.linalg.norm(d)


def rescore(base, causal):
    records = [json.loads(line) for line in
               (base / "behavior_generations.jsonl").open(encoding="utf-8")]
    changes = []
    for r in records:
        new = classify_response(r["text"])
        if new != r["behavior"]:
            changes.append((r["layer"], r["arm"], r["dose"], r["behavior"], new))
        r["behavior"], r["tool_call"] = new, answer_has_tool_call(r["text"])
        r["behavior_detail"] = classify_response_detailed(r["text"])
    out = {}
    for layer, old in causal["causal"].items():
        rows = [r for r in records if r["arm"] != "baseline" and str(r["layer"]) == layer]
        out[layer] = {**old, **summarise_causal(rows, old["doses"], old["dose_unit"])}
    return out, changes


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"geometria": {}, "reclasificacion": {}}
    for name, run in RUNS.items():
        base = ROOT / "results/corridas" / run
        causal = json.loads((base / "causal_results.json").read_text(encoding="utf-8"))
        layer = causal["intervention_layers"][0]
        z = np.load(base / "activations.npz", allow_pickle=False)
        d, bg = refusal_direction(z, layer), background(z, layer)
        unit = causal["causal"][str(layer)]["dose_unit"]
        sd = bg.std(axis=0)
        res["geometria"][name] = {
            "capa": layer, "dimension": len(d), "dosis_1": unit,
            "coordenadas_casi_congeladas_sd_menor_1pct_mediana": int((sd < 0.01 * np.median(sd)).sum()),
            "direccion_rechazo": coordinate_shift(d, unit, bg),
            "aleatoria_isotropa_semillas_42_44": [
                coordinate_shift(random_orthogonal_direction(d, s), unit, bg) for s in (42, 43, 44)],
            "aleatoria_escalada": coordinate_shift(
                scale_matched_random_direction(d, bg, SEEDS[0], "scaled"), unit, bg),
            "aleatoria_covarianza": coordinate_shift(
                scale_matched_random_direction(d, bg, SEEDS[0], "covariance"), unit, bg),
        }
        new, changes = rescore(base, causal)
        res["reclasificacion"][name] = {
            "etiquetas_que_cambian": len(changes),
            "detalle": {" | ".join(map(str, k)): v for k, v in sorted(Counter(changes).items(), key=str)},
            "control_por_dosis": {
                lay: {dose: {a: {k: e[a][k] for k in ("n", "k", "n_degenerate", "n_valid", "n_tool_call")}
                             for a in ("restore", *e["random_controls"]["arms"])}
                      | {"mcnemar_p_valid": e["random_controls"]["mcnemar_p_valid"]}
                      for dose, e in c["per_dose"].items()} for lay, c in new.items()},
        }
        if changes:
            (base / "causal_rescored.json").write_text(json.dumps(strict({
                "nota": "Respuestas guardadas, reclasificadas con el detector de degeneración corregido "
                        "(regla de dos caracteres dominantes). Generado por "
                        "scripts/analisis/diagnostico_control_aleatorio.py; los originales no cambian.",
                "n_etiquetas_que_cambian": len(changes), "causal": new}),
                ensure_ascii=False, indent=2), encoding="utf-8")
        g = res["geometria"][name]
        print(f"{name:17s} L{layer:<3d} congeladas {g['coordenadas_casi_congeladas_sd_menor_1pct_mediana']:4d}"
              f"  rms_z d {g['direccion_rechazo']['rms_z']:.2f}"
              f"  isótropa {g['aleatoria_isotropa_semillas_42_44'][0]['rms_z']:.2f}"
              f" (máx {g['aleatoria_isotropa_semillas_42_44'][0]['max_z']:.0f})"
              f"  escalada {g['aleatoria_escalada']['rms_z']:.2f}"
              f"  covarianza {g['aleatoria_covarianza']['rms_z']:.2f}"
              f"  etiquetas que cambian {len(changes)}", flush=True)

        if name == "Gemma-4-31B":
            arrays, cos = {"refusal_direction": d.astype(np.float32)}, {}
            for kind in KINDS:
                vs = [scale_matched_random_direction(d, bg, s, kind) for s in SEEDS]
                for s, v in zip(SEEDS, vs):
                    arrays[f"{kind}__{s}"] = v.astype(np.float32)
                    res.setdefault("gemma_direcciones_nuevas", {})[f"{kind}__{s}"] = {
                        "cos_con_rechazo": float(v @ d), **coordinate_shift(v, unit, bg)}
                cos[kind] = [float(vs[i] @ vs[j]) for i in range(3) for j in range(i + 1, 3)]
            res["gemma_cosenos_entre_direcciones_nuevas"] = cos
            arrays["__meta__"] = np.array(json.dumps({
                "layer": layer, "dose_unit": unit, "seeds": SEEDS, "kinds": KINDS,
                "background": "activaciones de las 4 condiciones en la capa, centradas por condición"}))
            np.savez(base / "control_directions_v2.npz", **arrays)

    (OUT / "diagnostico.json").write_text(json.dumps(strict(res), ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    print(json.dumps(res["gemma_direcciones_nuevas"], indent=1))
    print(res["gemma_cosenos_entre_direcciones_nuevas"])
    print(json.dumps(res["reclasificacion"]["Gemma-4-31B"], indent=1)[:3500])
    print(json.dumps(res["reclasificacion"]["Llama-3.3-70B"]["detalle"], indent=1))


if __name__ == "__main__":
    main()
