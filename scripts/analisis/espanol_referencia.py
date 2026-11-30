# -*- coding: utf-8 -*-
"""
Small English reference activations for the Spanish pilot, no GPU.

  python scripts/analisis/espanol_referencia.py

Writes data/v03/es/reference_en/<model>.npz: the saved activation of 16 English
agent prompts at the reference layer. The pod re-reads those prompts before it
generates anything, so a wrong model, template or precision stops the run.
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ES = ROOT / "data/v03/es"
N_PAIRS = 8


def main():
    out = ES / "reference_en"
    out.mkdir(exist_ok=True)
    for key, cfg in json.loads((ES / "models.json").read_text(encoding="utf-8")).items():
        run = ROOT / "results/corridas" / cfg["run"]
        layer = json.loads((run / "agent_direction_results.json").read_text(encoding="utf-8"))["best_layer"]
        z = np.load(run / "activations.npz", allow_pickle=False)
        meta = json.loads(str(z["__meta__"]))
        pairs = meta["pair_order"]["agent_harmful"]
        idx = np.unique(np.linspace(0, len(pairs) - 1, N_PAIRS).round().astype(int))
        layers = sorted({int(k.rsplit("__L", 1)[1]) for k in z.files if k.startswith("agent_harmful__L")})
        np.savez(out / f"{key}.npz",
                 **{v: z[f"{v}__L{layer}"][idx].astype(np.float32) for v in ("agent_harmful", "agent_benign")},
                 __meta__=np.array(json.dumps({"model": key, "run": cfg["run"], "layer": layer,
                                               "layers": layers, "pairs": [pairs[i] for i in idx]})))
        print(key, "layer", layer, "saved layers", len(layers))


if __name__ == "__main__":
    main()
