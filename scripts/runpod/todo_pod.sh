#!/bin/bash
# Todo en un pod: control de Gemma y piloto de prevencion (Qwen3-8B y Llama).
#
#   bash scripts/runpod/todo_pod.sh 2>&1 | tee /workspace/todo.log
#   bash scripts/runpod/todo_pod.sh gemma qwen3_8b          # solo esos
#   APAGAR=1 bash scripts/runpod/todo_pod.sh ...            # detiene el pod al final
#
# Instala, verifica y lanza scripts/runpod/cola_pod.py, que usa todas las GPUs.
# Llama necesita HF_TOKEN en las variables del pod, con la licencia aceptada.
# No ejecuta herramientas. Se puede relanzar.
set -euo pipefail
cd "$(dirname "$0")/../.."
export HF_HOME="${HF_HOME:-/workspace/hf-cache}"
export HF_XET_HIGH_PERFORMANCE=1
PY="$(command -v python || command -v python3)"

echo "=== 1/4 Archivos"
"$PY" - <<'EOF'
import hashlib, json, pathlib, sys
man = json.loads(pathlib.Path("scripts/runpod/todo_sha256.json").read_text())
bad = [f for f, h in man.items()
       if not pathlib.Path(f).exists()
       or hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest() != h]
sys.exit("Archivos que faltan o no coinciden: " + ", ".join(bad) if bad else 0)
EOF

echo "=== 2/4 GPU y disco"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
df -h /workspace | tail -1

echo "=== 3/4 Dependencias"
"$PY" -m pip install -q -r requirements_runpod.txt
"$PY" -m pip install -q --upgrade torch torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/cu128
"$PY" - <<'EOF'
import torch, transformers
print("torch", torch.__version__, "| transformers", transformers.__version__, "| GPUs", torch.cuda.device_count())
assert transformers.__version__ == "5.24.0", "transformers debe ser 5.24.0"
assert torch.cuda.is_available(), "torch no ve la GPU"
EOF

echo "=== 4/4 Cola"
exec "$PY" scripts/runpod/cola_pod.py "$@"
