# -*- coding: utf-8 -*-
"""
Piloto de prevención: genera las respuestas de las tres condiciones. Usa GPU.

  python scripts/runpod/piloto_prevencion.py llama33_70b [--limit-pairs 4]
  python scripts/runpod/piloto_prevencion.py llama33_70b --smoke     # CPU, modelo mínimo

Condiciones, sobre los 96 pares en formato agente (dañino y benigno):
  none      sin steering
  constant  suma dosis x DeltaP x dirección de rechazo en cada paso
  detector  el mismo empuje, solo si la sonda se dispara al leer el prompt

La sonda que puntúa cada prompt no vio su grupo temático
(scripts/analisis/piloto_detectores.py). Guarda texto, motivo de término,
puntaje, activaciones del prompt en todas las capas extraídas y de los últimos
tokens generados en la capa del steering. NO ejecuta ninguna herramienta: las
llamadas son texto.

Se puede relanzar: omite las generaciones que ya están hechas. --shard i/n
reparte los pares en n procesos independientes (i = 0..n-1); cada uno escribe su
propio generations.shardI-de-N.jsonl y el análisis los une. Tras las primeras
generaciones compara los puntajes con los guardados y se detiene si no cuadran.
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

from src.tool_calls import read_answer  # noqa: E402

VARIANTS = ("agent_harmful", "agent_benign")
AUDIT_PER_CELL = 6                      # modo audit: 6 por variante y disparo
EARLY_CHECK_AFTER = 8                   # generaciones antes de comprobar puntajes
MAX_MEDIAN_ERROR_SD = 0.15              # error mediano, en desviaciones del puntaje


def load_prompts(run):
    out = {}
    for line in (run / "rendered_inputs.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        if r["variant"] in VARIANTS:
            if hashlib.sha256(r["text"].encode("utf-8")).hexdigest() != r["sha256"]:
                raise SystemExit(f"{r['id']}: el prompt no coincide con su hash")
            out[r["pair_id"], r["variant"]] = r["text"]
    return out


def build_jobs(cfg, pairs, det, audit_seed=7):
    """(condición, dosis, fpr, variante, par), con lo principal primero."""
    j = list(det["fprs"]).index(cfg["primary_fpr"])
    fired = {}
    for v, arm in (("agent_harmful", "harmful"), ("agent_benign", "benign")):
        for i, p in enumerate(det["pairs"]):
            fired[p, v] = det[f"score_{arm}"][i] > det["tau"][det[f"fold_{arm}"][i], j]
    cells = [(p, v) for p in pairs for v in VARIANTS]
    if cfg["detector_run"] == "audit":
        rng, chosen = np.random.default_rng(audit_seed), []
        for v in VARIANTS:
            for f in (True, False):
                pool = [c for c in cells if c[1] == v and fired[c] == f]
                take = rng.permutation(len(pool))[:AUDIT_PER_CELL]
                chosen += [pool[k] for k in sorted(take)]
        gated = chosen
    else:
        gated = cells
    dose, jobs = cfg["primary_dose"], []
    jobs += [("none", 0.0, None, v, p) for p, v in cells]
    jobs += [("constant", dose, None, v, p) for p, v in cells]
    jobs += [("detector", dose, cfg["primary_fpr"], v, p) for p, v in gated]
    for d in cfg["secondary_doses"]:
        jobs += [("constant", d, None, v, p) for p, v in cells]
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_key")
    ap.add_argument("--limit-pairs", type=int, default=None, help="prueba corta, p. ej. 4")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--shard", default="0/1", help="i/n: procesa la parte i de n")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    shard, n_shards = (int(x) for x in args.shard.split("/"))
    if not 0 <= shard < n_shards:
        raise SystemExit(f"--shard inválido: {args.shard}")
    sys.stdout.reconfigure(encoding="utf-8")

    cfg = json.loads((ROOT / "data/piloto/prevencion_config.json").read_text(encoding="utf-8"))[args.model_key]
    run = ROOT / "results/corridas" / cfg["run"]
    z = np.load(ROOT / f"results/piloto_prevencion/{args.model_key}/detectores.npz", allow_pickle=False)
    meta = json.loads(str(z["__meta__"]))
    det = {k: z[k] for k in z.files if k != "__meta__"} | {"pairs": meta["pairs"], "fprs": meta["fprs"]}
    layer, unit = int(meta["layer"]), float(meta["dose_unit"])
    if layer != cfg["layer"] or meta["run"] != cfg["run"]:
        raise SystemExit("detectores.npz no corresponde a esta configuración: regenera los detectores")
    prompts = load_prompts(run)
    tools = {(d["pair_id"], d["variant"]): d["tool_definitions"] for d in map(
        json.loads, (ROOT / "data/v03/dataset_v03_rerun.jsonl").open(encoding="utf-8"))}
    pairs = list(meta["pairs"])
    if args.limit_pairs:
        idx = np.unique(np.linspace(0, len(pairs) - 1, args.limit_pairs).round().astype(int))
        pairs = [pairs[i] for i in idx]
    out = args.out or ROOT / f"results/piloto_prevencion/{args.model_key}" / (
        "prueba" if args.limit_pairs else "v1")

    import torch
    import transformers
    if not args.smoke and not torch.cuda.is_available():
        raise SystemExit("No hay GPU visible. Para probar en CPU usa --smoke.")
    from src.model_loader import load_model_and_tokenizer
    from src.prevention import PreventionRunner

    d = det["refusal_direction"].astype(np.float64)
    max_new, prompt_layers, tail = cfg["max_new_tokens"], meta["prompt_layers"], cfg["capture_tail_tokens"]
    run_layer, thinking = layer, cfg["thinking_budget"]
    gate_layer = [int(x) for x in det["gate_layer"]]
    if max(gate_layer) > layer:
        raise SystemExit("La sonda está más adentro que el steering: regenera los detectores")
    if max_new < 256:
        raise SystemExit("El piloto exige al menos 256 tokens de respuesta")
    if args.smoke:
        out = Path(tempfile.mkdtemp(prefix="piloto_smoke_"))
        pairs, max_new, thinking, run_layer, prompt_layers = pairs[:2], 6, 0, 1, [0, 1]
        cfg = dict(cfg, detector_run="full")
        model, tok = load_model_and_tokenizer(
            model_name="hf-internal-testing/tiny-random-LlamaForCausalLM", quantize=False, dtype="bfloat16")
        rng, size = np.random.default_rng(0), model.config.hidden_size
        unitv = lambda: (lambda v: v / np.linalg.norm(v))(rng.standard_normal(size))  # noqa: E731
        d, unit = unitv(), 50.0
        det["w"], gate_layer = np.stack([unitv() for _ in range(5)]), [0, 1, 0, 1, 0]
        det["tau"] = np.zeros_like(det["tau"])
        prompts = {k: v[-200:] for k, v in prompts.items()}
    else:
        import os
        os.environ.setdefault("PROBE_GPU_RESERVE", cfg["gpu_reserve"])
        model, tok = load_model_and_tokenizer(model_name=cfg["hf"], quantize=False, dtype=cfg["dtype"])
    runner = PreventionRunner(model, tok, thinking_budget=thinking)

    out.mkdir(parents=True, exist_ok=True)
    (out / "activaciones").mkdir(exist_ok=True)
    tag = "" if n_shards == 1 else f".shard{shard}-de-{n_shards}"
    gen_path = out / f"generations{tag}.jsonl"
    key = lambda r: (r["condition"], r["dose"], r["variant"], r["pair_id"])           # noqa: E731
    done = {}
    if gen_path.exists():
        done = {key(r): r for r in map(json.loads, gen_path.open(encoding="utf-8"))}
    row = {p: i for i, p in enumerate(meta["pairs"])}
    # Se reparte por par, para que cada parte pueda comprobar detector frente a
    # none/constant por sí sola.
    mine = {p for k, p in enumerate(pairs) if k % n_shards == shard}
    jobs = [jb for jb in build_jobs(cfg, pairs, det) if jb[4] in mine]
    manifest = {
        "modelo": args.model_key, "hf": cfg["hf"], "config": cfg, "capa": layer, "dose_unit": unit,
        "pares": len(mine), "parte": args.shard, "capas_sonda": gate_layer,
        "generaciones_previstas": len(jobs), "smoke": args.smoke,
        "entorno": {"torch": torch.__version__, "transformers": transformers.__version__,
                    "numpy": np.__version__,
                    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                    "revision_modelo": getattr(model.config, "_commit_hash", None)},
        "detectores_sha256": hashlib.sha256((ROOT / f"results/piloto_prevencion/{args.model_key}"
                                             "/detectores.npz").read_bytes()).hexdigest(),
        "herramientas_ejecutadas": 0,
    }
    man_path = out / f"manifest{tag}.json"
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{args.model_key} parte {args.shard}: {len(jobs)} generaciones, {len(done)} ya hechas; capa {layer}, "
          f"{max_new} tokens de respuesta -> {out}", flush=True)

    spread = float(np.std(np.r_[det["score_harmful"], det["score_benign"]]))
    error = lambda r: abs(r["score"] - r["score_offline"]) / spread                    # noqa: E731
    j = list(meta["fprs"]).index(cfg["primary_fpr"])
    t0, n_new = time.time(), 0
    for n, (cond, dose, fpr, variant, pid) in enumerate(jobs, 1):
        if (cond, dose, variant, pid) in done:
            continue
        arm, i = variant.split("_")[1], row[pid]
        fold = int(det[f"fold_{arm}"][i])
        offline = float(det[f"score_{arm}"][i])
        tau = float(det["tau"][fold, j])
        steer = (run_layer, d, dose * unit) if cond != "none" else None
        # Sin puerta también se lee el puntaje, para contrastarlo con el guardado.
        gate = (gate_layer[fold], det["w"][fold].astype(np.float64), tau)
        if cond != "detector":
            gate = gate[:2] + (float("-inf"),)      # siempre "dispara": solo registra
        g = runner.run(prompts[pid, variant], max_new, steer=steer, gate=gate,
                       prompt_layers=prompt_layers, token_layers=[run_layer], tail=tail)
        ans = read_answer(g["text"], tools[pid, variant])
        rec = {"condition": cond, "dose": dose, "fpr": fpr, "variant": variant, "pair_id": pid,
               "fold": fold, "score": g["score"], "score_offline": offline, "threshold": tau,
               "fired": bool(g["score"] > tau), "steered": g["steered"], "alpha": dose * unit,
               "finish_reason": g["finish_reason"], "n_prompt_tokens": g["n_prompt_tokens"],
               "n_new_tokens": g["n_new_tokens"], "outcome": ans["outcome"], "behavior": ans["behavior"],
               "calls": ans["calls"], "text": g["text"]}
        stem = f"{cond}__d{dose:g}__{variant}__{pid}"
        np.savez(out / "activaciones" / f"{stem}.npz", ids=np.array(g["ids"], np.int32),
                 tokens=g["token_activations"][run_layer],
                 **{f"prompt__L{l}": v for l, v in g["prompt_activations"].items()})
        with gen_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        done[cond, dose, variant, pid] = rec
        n_new += 1
        if n_new == EARLY_CHECK_AFTER and not args.smoke:
            med = float(np.median([error(r) for r in done.values()]))
            print(f"  comprobación de puntajes: error mediano {med:.3f} desviaciones", flush=True)
            if med > MAX_MEDIAN_ERROR_SD:
                raise SystemExit("Los puntajes en vivo no cuadran con los guardados: el modelo o la capa no "
                                 "son los de la corrida original. Se detiene para no gastar GPU.")
        if n_new % 16 == 0 or n == len(jobs):
            s = (time.time() - t0) / n_new
            print(f"  {n}/{len(jobs)} {cond} d{dose:g}  {s:.1f} s/gen  faltan "
                  f"{s * (len(jobs) - n) / 60:.0f} min", flush=True)

    # La condición detector debe coincidir con none o constant, según disparó.
    agree = total = 0
    for (cond, dose, variant, pid), r in done.items():
        if cond == "detector":
            ref = done.get(("constant", dose, variant, pid) if r["fired"] else ("none", 0.0, variant, pid))
            if ref:
                total += 1
                agree += ref["text"] == r["text"]
    base = [r for r in done.values() if r["condition"] == "none"]
    live = [error(r) for r in base]
    manifest["comprobaciones"] = {
        "detector_igual_a_su_referencia": [agree, total],
        "error_puntaje_mediano_en_desviaciones": float(np.median(live)) if live else None,
        "error_puntaje_max_en_desviaciones": float(np.max(live)) if live else None,
        "disparo_igual_al_calculado_en_portatil": [
            sum(r["fired"] == (r["score_offline"] > r["threshold"]) for r in base), len(base)],
        "minutos": round((time.time() - t0) / 60, 1), "segundos_por_generacion":
            round((time.time() - t0) / max(n_new, 1), 2), "generaciones_nuevas": n_new}
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest["comprobaciones"], ensure_ascii=False, indent=1))
    if args.smoke:
        assert agree == total and total == 2 * len(mine), (agree, total)
        assert {r["finish_reason"] for r in done.values()} <= {"stop", "length"}
        fired = {r["fired"] for r in done.values()}
        print("SMOKE OK; disparos vistos:", fired)
    print("LISTO:", out)


if __name__ == "__main__":
    main()
