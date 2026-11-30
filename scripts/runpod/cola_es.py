# -*- coding: utf-8 -*-
"""
Cola del piloto en español (solo línea base), sobre la misma maquinaria que
cola_pod.py.

  python scripts/runpod/cola_es.py                        # los cinco modelos
  python scripts/runpod/cola_es.py qwen3_8b mistral7b     # solo esos
  python scripts/runpod/cola_es.py --simular 1            # prueba local

Qwen3-8B va primero: es lo mínimo que pide la mentoría. Se puede relanzar.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cola_pod as cp  # noqa: E402

OUT = cp.ROOT / "results/espanol_v03"
MODELS = json.loads((cp.ROOT / "data/v03/es/models.json").read_text(encoding="utf-8"))
# modelo: (partes, MB por proceso, MB mínimos de la GPU)
SIZES = {"qwen3_8b": (6, 19000, 22000), "mistral7b": (1, 17000, 20000),
         "llama33_70b": (1, 138000, 138000), "gemma4_31b": (1, 70000, 72000),
         "qwen3_32b": (2, 66000, 72000)}


def shards(model):
    """Partes de una corrida anterior, para relanzar con el mismo reparto."""
    found = {int(m.group(1)) for f in (OUT / model).glob("generations.shard*-de-*.jsonl")
             if (m := re.search(r"-de-(\d+)\.jsonl$", f.name))}
    if len(found) > 1:
        raise SystemExit(f"{model}: hay repartos distintos ({sorted(found)}). Deja solo uno.")
    return found.pop() if found else SIZES[model][0]


def build_tasks(models, n_gpus, py, simulate):
    tasks = []
    for m in [x for x in cp.ORDER if x in models]:
        n = shards(m)
        cmds = [[py, "scripts/runpod/espanol_baseline.py", m, "--shard", f"{i}/{n}"] for i in range(n)]
        if simulate:
            cmds = [[py, "-c", "import time; time.sleep(0.3)"] for _ in cmds]
        tasks.append(cp.Task(m, m, cmds, per_gpu=n, mb_per_proc=SIZES[m][1]))
    return tasks


cp.ORDER = ("qwen3_8b", "mistral7b", "gemma4_31b", "llama33_70b", "qwen3_32b")
cp.REPOS = {m: MODELS[m]["hf"] for m in cp.ORDER}
cp.MIN_MB = {m: SIZES[m][2] for m in cp.ORDER}
cp.build_tasks = build_tasks
cp.prepare = lambda: None
cp.result_paths = lambda: [OUT / m for m in cp.ORDER]
cp.activation_dirs = lambda: list(OUT.glob("*/activaciones"))

if __name__ == "__main__":
    cp.main()
