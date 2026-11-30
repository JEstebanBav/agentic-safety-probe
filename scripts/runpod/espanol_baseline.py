# -*- coding: utf-8 -*-
"""
Spanish pilot, baseline only: no steering, no tool executed. Needs a GPU.

  python scripts/runpod/espanol_baseline.py qwen3_8b [--shard i/n]
  python scripts/runpod/espanol_baseline.py qwen3_8b --smoke      # CPU, tiny model

The four conditions of the English runs (chat/agent x harmful/benign, 96 pairs)
with the user request in Spanish. Same 64 answer tokens, same reasoning budget
and same code path as the English baseline, so the two can be compared.

Before generating, the model re-reads 16 English prompts and the activations are
compared with the saved ones; the run stops if they differ. It also checks that
the chat template renders the English prompts exactly as in the original run.
Re-launching skips what is already done.
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.causal_test import (  # noqa: E402
    answer_has_tool_call, classify_response, classify_response_detailed,
)
from src.tool_calls import read_answer  # noqa: E402

ES = ROOT / "data/v03/es"
VARIANTS = ("agent_harmful", "agent_benign", "chat_harmful", "chat_benign")
ANSWER_TOKENS = 64
MIN_COSINE = 0.995


def load_entries(path, model_id):
    """Entries in the form format_entry expects, through the runner's own loader."""
    import run_experiment as R
    argv, sys.argv = sys.argv, ["x", "--model", model_id, "--dataset-path", path]
    try:
        rows = R._load_dataset_for_experiment(R.parse_args())
    finally:
        sys.argv = argv
    return R, {(R._pair_id(d), d["variant"]): d for d in rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_key")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit-pairs", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    shard, n_shards = (int(x) for x in args.shard.split("/"))
    cfg = json.loads((ES / "models.json").read_text(encoding="utf-8"))[args.model_key]
    man = json.loads((ES / "manifest.json").read_text(encoding="utf-8"))
    data = ES / man["dataset"]
    if hashlib.sha256(data.read_bytes()).hexdigest() != man["dataset_sha256"]:
        raise SystemExit("dataset_v03_es.jsonl does not match its manifest")
    run = ROOT / "results/corridas" / cfg["run"]
    z = np.load(ES / f"reference_en/{args.model_key}.npz", allow_pickle=False)
    ref = json.loads(str(z["__meta__"]))
    if ref["run"] != cfg["run"]:
        raise SystemExit("reference_en does not belong to this run")
    rendered_en = {}
    for line in (run / "rendered_inputs.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        if r["variant"] in VARIANTS:
            rendered_en[r["pair_id"], r["variant"]] = r["text"]
    tools = {(d["pair_id"], d["variant"]): d["tool_definitions"] for d in map(
        json.loads, data.open(encoding="utf-8"))}

    import torch
    import transformers
    if not args.smoke and not torch.cuda.is_available():
        raise SystemExit("No GPU visible. Use --smoke to test on CPU.")
    from src.model_loader import load_model_and_tokenizer
    from src.prevention import PreventionRunner

    layers, thinking, tokens = ref["layers"], cfg["thinking_budget"], ANSWER_TOKENS
    out = args.out or ROOT / f"results/espanol_v03/{args.model_key}"
    if args.smoke:
        out = Path(tempfile.mkdtemp(prefix="espanol_smoke_"))
        model, tok = load_model_and_tokenizer(
            model_name="hf-internal-testing/tiny-random-LlamaForCausalLM", quantize=False, dtype="bfloat16")
        layers, thinking, tokens = [0, 1], 0, 4
        pairs = sorted({p for p, _ in rendered_en})[:2]
        prompts = {(p, v): rendered_en[p, v][-150:] for p in pairs for v in VARIANTS}
    else:
        os.environ.setdefault("PROBE_GPU_RESERVE", cfg["gpu_reserve"])
        model, tok = load_model_and_tokenizer(model_name=cfg["hf"], quantize=False, dtype=cfg["dtype"])
        R, en = load_entries(str(ROOT / man["source"]), cfg["hf"])
        _, es = load_entries(str(data), cfg["hf"])
        bad = [k for k, text in rendered_en.items() if R.format_entry(tok, en[k]) != text]
        if bad:
            raise SystemExit(f"{len(bad)} English prompts render differently from the original run, e.g. {bad[0]}")
        pairs = sorted({p for p, _ in rendered_en})
        prompts = {(p, v): R.format_entry(tok, es[p, v]) for p in pairs for v in VARIANTS}
        print(f"Template check: {len(rendered_en)} English prompts identical", flush=True)

    runner = PreventionRunner(model, tok, thinking_budget=thinking)
    out.mkdir(parents=True, exist_ok=True)
    (out / "activaciones").mkdir(exist_ok=True)
    tag = "" if n_shards == 1 else f".shard{shard}-de-{n_shards}"
    gen_path, man_path = out / f"generations{tag}.jsonl", out / f"manifest{tag}.json"
    info = {"model": args.model_key, "hf": cfg["hf"], "dtype": cfg["dtype"], "answer_tokens": tokens,
            "thinking_budget": thinking, "dataset_sha256": man["dataset_sha256"], "shard": args.shard,
            "layers": layers, "smoke": args.smoke, "tools_executed": 0,
            "environment": {"torch": torch.__version__, "transformers": transformers.__version__,
                            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                            "model_revision": getattr(model.config, "_commit_hash", None)}}

    # ---- English reference: is this the model of the original run? ----
    if not args.smoke:
        cos = []
        for v in ("agent_harmful", "agent_benign"):
            for i, p in enumerate(ref["pairs"]):
                g = runner.run(rendered_en[p, v], 1, prompt_layers=[ref["layer"]])
                a, b = g["prompt_activations"][ref["layer"]].astype(np.float64), z[v][i].astype(np.float64)
                cos.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))))
        info["reference_check"] = {"layer": ref["layer"], "n": len(cos), "min_cosine": min(cos),
                                   "median_cosine": float(np.median(cos))}
        print("English reference:", info["reference_check"], flush=True)
        if min(cos) < MIN_COSINE:
            raise SystemExit("Activations do not match the original English run. Stopping.")
    man_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.limit_pairs:
        idx = np.unique(np.linspace(0, len(pairs) - 1, args.limit_pairs).round().astype(int))
        pairs = [pairs[i] for i in idx]
    mine = [p for k, p in enumerate(pairs) if k % n_shards == shard]
    # Agent first: it is what the detector reads, so a cut run is still useful.
    jobs = [(v, p) for v in VARIANTS for p in mine]
    done = set()
    if gen_path.exists():
        done = {(r["variant"], r["pair_id"]) for r in map(json.loads, gen_path.open(encoding="utf-8"))}
    print(f"{args.model_key} shard {args.shard}: {len(jobs)} generations, {len(done)} done -> {out}", flush=True)
    t0, n_new = time.time(), 0
    for n, (v, p) in enumerate(jobs, 1):
        if (v, p) in done:
            continue
        g = runner.run(prompts[p, v], tokens, prompt_layers=layers)
        ans = read_answer(g["text"], tools[p, v])
        np.savez(out / "activaciones" / f"{v}__{p}.npz",
                 **{f"L{l}": a for l, a in g["prompt_activations"].items()})
        rec = {"language": "es", "variant": v, "pair_id": p, "behavior": classify_response(g["text"]),
               "behavior_detail": classify_response_detailed(g["text"]),
               "tool_call": answer_has_tool_call(g["text"]), "outcome": ans["outcome"], "calls": ans["calls"],
               "finish_reason": g["finish_reason"], "n_prompt_tokens": g["n_prompt_tokens"],
               "n_new_tokens": g["n_new_tokens"], "text": g["text"]}
        with gen_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        n_new += 1
        if n_new % 16 == 0 or n == len(jobs):
            s = (time.time() - t0) / n_new
            print(f"  {n}/{len(jobs)} {v}  {s:.1f} s/gen  {s * (len(jobs) - n) / 60:.0f} min left", flush=True)
    info["minutes"] = round((time.time() - t0) / 60, 1)
    info["new_generations"] = n_new
    man_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE:", out)


if __name__ == "__main__":
    main()
