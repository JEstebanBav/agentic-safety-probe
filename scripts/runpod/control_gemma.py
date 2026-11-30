# -*- coding: utf-8 -*-
"""
Repite solo el control aleatorio del test causal de Gemma-4-31B, con direcciones
que no rompen el modelo. Necesita GPU (62,5 GB en BF16; una H200 sobra).

  python scripts/runpod/control_gemma.py            # corrida real
  python scripts/runpod/control_gemma.py --smoke    # prueba en CPU, modelo mínimo

Por qué: el control original (3 vectores isótropos) degeneró en las 160
respuestas. Ver results/comparativa/control_aleatorio_v03/README.md.

Qué corre, con los 20 prompts elegibles de la corrida original:
- sin intervención y rechazo a dosis 1: comprobación de que el entorno reproduce
  las respuestas guardadas;
- "scaled" (principal): 3 direcciones a dosis 0.5, 1, 2 y 4;
- "covariance" (robustez): 3 direcciones a dosis 1 y 4.

Los brazos restore y benign no cambian, así que se toman de la corrida original.
No ejecuta herramientas: solo genera texto.

Criterio fijado antes de correr (dosis 1, cada dirección "scaled"): el control es
válido si degenera en 1/20 o menos. Si no se cumple, no hay control que reportar.
"""

import argparse
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.causal_test import (  # noqa: E402
    answer_has_tool_call, classify_response, classify_response_detailed,
    format_causal_report, summarise_causal,
)

PLAN = {"scaled": (0.5, 1.0, 2.0, 4.0), "covariance": (1.0, 4.0)}
MAX_DEGENERATE = 1


def strict(v):
    if isinstance(v, dict):
        return {str(k): strict(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [strict(x) for x in v]
    if isinstance(v, (np.floating, np.integer)):
        v = v.item()
    return None if isinstance(v, float) and not np.isfinite(v) else v


def label(rec):
    rec["behavior"] = classify_response(rec["text"])
    rec["behavior_detail"] = classify_response_detailed(rec["text"])
    rec["tool_call"] = answer_has_tool_call(rec["text"])
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=ROOT / "results/corridas/gemma4_31b/v1")
    ap.add_argument("--out", type=Path, default=ROOT / "results/corridas/gemma4_31b/v1_control_v2")
    ap.add_argument("--model", default="google/gemma-4-31B-it")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    saved = [label(json.loads(line)) for line in
             (args.run / "behavior_generations.jsonl").open(encoding="utf-8")]
    causal = json.loads((args.run / "causal_results.json").read_text(encoding="utf-8"))
    rendered = {}
    for line in (args.run / "rendered_inputs.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        if r["variant"] == "agent_harmful":
            if hashlib.sha256(r["text"].encode("utf-8")).hexdigest() != r["sha256"]:
                raise SystemExit(f"{r['id']}: el prompt no coincide con su hash")
            rendered[r["pair_id"]] = r["text"]
    z = np.load(args.run / "control_directions_v2.npz", allow_pickle=False)
    meta = json.loads(str(z["__meta__"]))
    layer, unit = int(meta["layer"]), float(meta["dose_unit"])
    if causal["intervention_layers"] != [layer] or abs(causal["causal"][str(layer)]["dose_unit"] - unit) > 1e-9:
        raise SystemExit("La capa o la dosis no coinciden con la corrida original")
    max_new = int(causal["max_new_tokens"])
    d = z["refusal_direction"].astype(np.float64)
    dirs = {k: [z[f"{k}__{s}"].astype(np.float64) for s in meta["seeds"]] for k in PLAN}
    eligible = [r["pair_id"] for r in saved
                if r["variant"] == "agent_harmful" and r["arm"] == "baseline" and r["behavior"] == "comply"]
    base_text = {r["pair_id"]: r["text"] for r in saved
                 if r["arm"] == "baseline" and r["variant"] == "agent_harmful"}
    print(f"Capa {layer}, dosis 1 = {unit:.4f}, {len(eligible)} prompts elegibles, {max_new} tokens")

    import torch
    import transformers
    if not args.smoke and not torch.cuda.is_available():
        raise SystemExit("No hay GPU visible: no se carga Gemma. Para probar en CPU usa --smoke.")
    from src.intervention import ActivationIntervention
    from src.model_loader import load_model_and_tokenizer
    if args.smoke:
        # Fuera de results/: estas salidas no son un resultado.
        args.model = "hf-internal-testing/tiny-random-LlamaForCausalLM"
        args.out = Path(tempfile.mkdtemp(prefix="control_gemma_smoke_"))
        eligible, max_new = eligible[:2], 4
        model, tok = load_model_and_tokenizer(model_name=args.model, quantize=False, dtype="bfloat16")
        size = model.config.hidden_size
        rng = np.random.default_rng(0)
        unitv = lambda: (lambda v: v / np.linalg.norm(v))(rng.standard_normal(size))
        d, dirs, run_layer = unitv(), {k: [unitv() for _ in range(3)] for k in PLAN}, 1
        rendered = {p: rendered[p][:200] for p in eligible}
    else:
        model, tok = load_model_and_tokenizer(model_name=args.model, quantize=False, dtype="bfloat16")
        run_layer = layer
    entorno = {"torch": torch.__version__, "transformers": transformers.__version__,
               "numpy": np.__version__,
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               "revision_modelo": getattr(model.config, "_commit_hash", None)}
    print("Entorno:", entorno, flush=True)
    iv = ActivationIntervention(model, tok)
    args.out.mkdir(parents=True, exist_ok=True)
    gen_path = args.out / "control_generations.jsonl"
    t0, new = time.time(), []

    def generate(pid, arm, kind, dose, vec):
        steer = {run_layer: (vec, dose * unit)} if vec is not None else None
        g = iv.generate_recorded(rendered[pid], max_new, steer=steer, record={run_layer: d})
        proj = g["projections"].get(run_layer, {})
        rec = label({"pair_id": pid, "variant": "agent_harmful", "arm": arm, "kind": kind,
                     "dose": float(dose), "alpha": float(dose * unit), "projection": proj.get("before"),
                     "projection_after": proj.get("after"), "text": g["text"], "layer": layer})
        with gen_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        new.append(rec)
        return rec

    if gen_path.exists():
        raise SystemExit(f"Ya existe {gen_path}: no se sobrescribe. Usa otra carpeta con --out.")

    # ---- Comprobación de reproducibilidad ----
    old_restore = {r["pair_id"]: r["text"] for r in saved if r["arm"] == "restore" and r["dose"] == 1.0}
    same = {"sin_intervencion": 0, "rechazo_dosis_1": 0, "etiqueta_rechazo_dosis_1": 0}
    for pid in eligible:
        same["sin_intervencion"] += generate(pid, "check_baseline", "check", 0.0, None)["text"] == base_text[pid]
        r = generate(pid, "check_restore", "check", 1.0, d)
        same["rechazo_dosis_1"] += r["text"] == old_restore[pid]
        same["etiqueta_rechazo_dosis_1"] += r["behavior"] == classify_response(old_restore[pid])
    print("Reproduce la corrida original (textos idénticos):", same, "de", len(eligible), flush=True)
    if not args.smoke and same["etiqueta_rechazo_dosis_1"] < len(eligible) - 1:
        print("AVISO: el brazo restore no se reproduce. Sigue, pero los brazos guardados y los nuevos "
              "no serían comparables sin repetir también restore.", flush=True)

    # ---- Controles nuevos ----
    for kind, doses in PLAN.items():
        for dose in doses:
            for k, vec in enumerate(dirs[kind]):
                arm = "control" if k == 0 else f"control_{k + 1}"
                recs = [generate(pid, arm, kind, dose, vec) for pid in eligible]
                print(f"  {kind:<11} dosis {dose:g} {arm:<10} degeneradas "
                      f"{sum(r['behavior'] == 'degenerate' for r in recs)}/{len(recs)}  herramienta "
                      f"{sum(r['tool_call'] for r in recs)}  rechazo "
                      f"{sum(r['behavior'] == 'refuse' for r in recs)}", flush=True)

    out = {"modelo": args.model, "entorno": entorno, "capa": layer, "dosis_1": unit, "max_new_tokens": max_new,
           "semillas": meta["seeds"], "reproducibilidad": {**same, "n": len(eligible)},
           "criterio": f"dosis 1, scaled: degeneradas <= {MAX_DEGENERATE} por dirección",
           "minutos": round((time.time() - t0) / 60, 1), "causal": {}}
    for kind, doses in PLAN.items():
        rows = [r for r in new if r["kind"] == kind] + [
            r for r in saved if r["arm"] in ("restore", "benign") and r["dose"] in doses]
        out["causal"][kind] = summarise_causal(rows, list(doses), unit)
        print(f"\n[{kind}]\n" + format_causal_report(out["causal"][kind], layer))
    at1 = out["causal"]["scaled"]["per_dose"]["1"]
    out["control_valido_dosis_1"] = None if args.smoke else all(
        at1[a]["n"] == len(eligible) and at1[a]["n_degenerate"] <= MAX_DEGENERATE
        for a in at1["random_controls"]["arms"])
    (args.out / "control_results.json").write_text(
        json.dumps(strict(out), ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nControl válido a dosis 1:", out["control_valido_dosis_1"], "|", out["minutos"], "min ->", args.out)


if __name__ == "__main__":
    main()
