# -*- coding: utf-8 -*-
"""
Cola de trabajos del pod: control de Gemma y piloto de prevención, en paralelo.

  python scripts/runpod/cola_pod.py                  # gemma, qwen3_8b y llama33_70b
  python scripts/runpod/cola_pod.py gemma llama33_70b
  python scripts/runpod/cola_pod.py --simular 2      # prueba local, sin GPU ni modelos

Cada GPU toma el siguiente trabajo cuyo modelo ya se descargó. Qwen3-8B corre en
varios procesos sobre la misma GPU (es pequeño y razona mucho); Llama se reparte
en partes entre GPUs (ocupa una entera). Un fallo no detiene a los demás. Se
puede relanzar: lo hecho se omite. Solo usa la biblioteca estándar.

APAGAR=1 detiene el pod al terminar (runpodctl): deja de cobrar la GPU y
conserva el volumen, que se sigue cobrando hasta que termines el pod.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("COLA_WORK", "/workspace"))
PILOT = ROOT / "results/piloto_prevencion"
GEMMA_OUT = ROOT / "results/corridas/gemma4_31b/v1_control_v2"
REPOS = {"gemma": "google/gemma-4-31B-it", "qwen3_8b": "Qwen/Qwen3-8B",
         "llama33_70b": "meta-llama/Llama-3.3-70B-Instruct"}
ORDER = ("gemma", "qwen3_8b", "llama33_70b")
MIN_MB = {"gemma": 78000, "qwen3_8b": 22000, "llama33_70b": 138000}
# 6 partes llenan sin huecos una H200 (6 a la vez), una de 80 GB (3) o una L40S (2).
QWEN_SHARDS, QWEN_MB_PER_PROC, GPU_MARGIN_MB = 6, 19000, 8000
DOWNLOAD = (
    "import sys; from huggingface_hub import snapshot_download; "
    "print(snapshot_download(sys.argv[1], ignore_patterns="
    "['original/*', 'metal/*', '*.pth', '*.gguf', 'consolidated*.safetensors']))")


class Task:
    def __init__(self, name, model, commands, per_gpu=1, mb_per_proc=None):
        self.name, self.model, self.commands, self.per_gpu = name, model, commands, per_gpu
        self.mb_per_proc = mb_per_proc
        self.state, self.gpu, self.t0, self.t1 = "en espera", None, None, None

    def minutes(self):
        return 0 if self.t0 is None else ((self.t1 or time.time()) - self.t0) / 60


def existing_shards(model):
    """Número de partes de una corrida anterior, para relanzar con el mismo reparto."""
    found = {int(m.group(1)) for f in (PILOT / model / "v1").glob("generations.shard*-de-*.jsonl")
             if (m := re.search(r"-de-(\d+)\.jsonl$", f.name))}
    if len(found) > 1:
        raise SystemExit(f"{model}: hay repartos distintos en v1 ({sorted(found)}). Deja solo uno.")
    if not found and (PILOT / model / "v1/generations.jsonl").exists():
        return 1
    return found.pop() if found else None


def build_tasks(models, n_gpus, py, simulate):
    tasks = []
    for m in [x for x in ORDER if x in models]:
        if m == "gemma":
            if (GEMMA_OUT / "control_results.json").exists():
                print("gemma: ya tiene resultados, se omite")
                continue
            cmds, per_gpu = [[py, "scripts/runpod/control_gemma.py"]], 1
            tasks.append(Task("gemma", m, cmds, per_gpu))
            continue
        n = existing_shards(m) or (QWEN_SHARDS if m == "qwen3_8b" else (1 if n_gpus == 1 else n_gpus + 1))
        cmds = [[py, "scripts/runpod/piloto_prevencion.py", m, "--shard", f"{i}/{n}"] for i in range(n)]
        if m == "qwen3_8b":
            tasks.append(Task(m, m, cmds, per_gpu=n, mb_per_proc=QWEN_MB_PER_PROC))
        else:
            tasks += [Task(f"{m} {i + 1}/{n}", m, [c]) for i, c in enumerate(cmds)]
    if simulate:
        for t in tasks:
            t.commands = [[py, "-c", "import time, sys; print('simulado', sys.argv[1:]); time.sleep(0.4)",
                           *c[1:]] for c in t.commands]
    return tasks


def prepare():
    """Aparta una corrida de Gemma a medias: control_gemma.py no sobrescribe."""
    if GEMMA_OUT.exists() and not (GEMMA_OUT / "control_results.json").exists():
        k = 1
        while (GEMMA_OUT.parent / f"v1_control_v2_parcial{k}").exists():
            k += 1
        shutil.move(GEMMA_OUT, GEMMA_OUT.parent / f"v1_control_v2_parcial{k}")
        print(f"gemma: corrida a medias movida a v1_control_v2_parcial{k}")


def result_paths():
    return [GEMMA_OUT, *(PILOT / m / "v1" for m in ("llama33_70b", "qwen3_8b"))]


def activation_dirs():
    return list(PILOT.glob("*/v1/activaciones"))


def stop_pod():
    """Detiene el pod. La sintaxis de runpodctl cambió entre versiones."""
    pod, key = os.environ["RUNPOD_POD_ID"], os.environ.get("RUNPOD_API_KEY")
    for cmd in (["runpodctl", "stop", "pod", pod], ["runpodctl", "pod", "stop", pod]):
        try:
            if subprocess.run(cmd).returncode == 0:
                return
        except FileNotFoundError:
            break
    if key:
        req = urllib.request.Request(f"https://rest.runpod.io/v1/pods/{pod}/stop", method="POST",
                                     headers={"Authorization": f"Bearer {key}"})
        try:
            urllib.request.urlopen(req, timeout=30)
            return
        except OSError as e:
            print(f"La API respondió {e}.", flush=True)
    print("No se pudo detener el pod: deténlo a mano en la consola.", flush=True)


def gpus():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    rows = [[x.strip() for x in line.split(",")] for line in out.strip().splitlines()]
    return [(int(i), name, int(mb)) for i, name, mb in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modelos", nargs="*", default=list(ORDER))
    ap.add_argument("--simular", type=int, default=0, metavar="N", help="N GPUs ficticias")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    bad = [m for m in args.modelos if m not in ORDER]
    if bad:
        raise SystemExit(f"Modelo desconocido: {bad}. Opciones: {', '.join(ORDER)}")
    sim, py = args.simular, sys.executable
    cards = [(i, "ficticia", 143000) for i in range(sim)] if sim else gpus()
    logs = WORK / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    if not sim:
        prepare()
    tasks = build_tasks(args.modelos, len(cards), py, sim)
    ready = {m: threading.Event() for m in ORDER}
    failed_dl, lock = set(), threading.Lock()
    print(f"{len(cards)} GPU: " + ", ".join(f"{i} {n} ({mb} MB)" for i, n, mb in cards))
    print("Trabajos: " + ", ".join(f"{t.name} ({len(t.commands)} procesos)" for t in tasks), flush=True)

    def download():
        for m in [x for x in ORDER if any(t.model == x for t in tasks)]:
            t0 = time.time()
            with (logs / f"descarga_{m}.log").open("a") as fh:
                cmd = [py, "-c", "pass"] if sim else [py, "-c", DOWNLOAD, REPOS[m]]
                rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
            if rc:
                failed_dl.add(m)
                hint = " Revisa HF_TOKEN y la licencia." if m == "llama33_70b" else ""
                print(f"DESCARGA FALLIDA {m}: ver {logs}/descarga_{m}.log.{hint}", flush=True)
            else:
                print(f"descarga {m}: {(time.time() - t0) / 60:.1f} min", flush=True)
            ready[m].set()

    def run(task, gpu, mb):
        cap = task.per_gpu
        if task.mb_per_proc:
            cap = max(1, min(task.per_gpu, (mb - GPU_MARGIN_MB) // task.mb_per_proc))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1",
                   OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "4"),
                   PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        pending, running, codes = list(enumerate(task.commands)), [], []
        while pending or running:
            while pending and len(running) < cap:
                i, cmd = pending.pop(0)
                fh = (logs / f"{task.name.replace(' ', '_').replace('/', '-')}_{i}.log").open("a")
                running.append((subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=fh,
                                                 stderr=subprocess.STDOUT), fh))
            for p, fh in list(running):
                if p.poll() is not None:
                    codes.append(p.returncode)
                    fh.close()
                    running.remove((p, fh))
            time.sleep(0.1 if sim else 2)
        return max(abs(c) for c in codes)

    def worker(gpu, name, mb):
        while True:
            with lock:
                waiting = [t for t in tasks if t.state == "en espera"]
                for t in waiting:
                    if t.model in failed_dl:
                        t.state = "omitido: descarga fallida"
                waiting = [t for t in tasks if t.state == "en espera" and mb >= MIN_MB[t.model]]
                task = next((t for t in waiting if ready[t.model].is_set()), None)
                if task:
                    task.state, task.gpu, task.t0 = "corriendo", gpu, time.time()
            if task:
                rc = run(task, gpu, mb)
                with lock:
                    task.t1, task.state = time.time(), "LISTO" if rc == 0 else f"FALLO (código {rc})"
                print(f"{task.name}: {task.state} en {task.minutes():.1f} min (GPU {gpu})", flush=True)
            elif waiting:
                time.sleep(0.1 if sim else 5)
            else:
                return

    threads = [threading.Thread(target=download, daemon=True)]
    threads += [threading.Thread(target=worker, args=c, daemon=True) for c in cards]
    t_start = time.time()
    for t in threads:
        t.start()
    last = 0
    while any(t.is_alive() for t in threads[1:]):
        time.sleep(0.2 if sim else 5)
        if time.time() - last > (1 if sim else 120):
            last = time.time()
            print(time.strftime("%H:%M") + " | " + " | ".join(
                f"{t.name}: {t.state}" + (f" {t.minutes():.0f} min" if t.t0 else "") for t in tasks), flush=True)
    for t in tasks:
        if t.state == "en espera":
            t.state = f"omitido: ninguna GPU tiene {MIN_MB[t.model]} MB"

    print(f"\n=== RESUMEN ({(time.time() - t_start) / 60:.0f} min)")
    for t in tasks:
        print(f"  {t.name:<22} {t.state}  {t.minutes():.1f} min")
    if not sim:
        # El nombre dice qué corrió: los resultados de dos pods no se pisan.
        tag = "todo" if set(args.modelos) == set(ORDER) else "-".join(m for m in ORDER if m in args.modelos)
        small, big = WORK / f"resultados_{tag}.tar.gz", WORK / f"activaciones_{tag}.tar"
        skip = lambda ti: None if "/activaciones" in ti.name else ti          # noqa: E731
        with tarfile.open(small, "w:gz") as tar:
            for p in result_paths():
                if p.exists():
                    tar.add(p, arcname=p.relative_to(ROOT).as_posix(), filter=skip)
            tar.add(logs, arcname="logs")
        with tarfile.open(big, "w") as tar:
            for p in activation_dirs():
                tar.add(p, arcname=p.relative_to(ROOT).as_posix())
        print(f"Descarga: {small} ({small.stat().st_size / 1e6:.1f} MB) y {big} "
              f"({big.stat().st_size / 1e9:.1f} GB). Después TERMINA el pod.", flush=True)
    ok = all(t.state == "LISTO" for t in tasks)
    if os.environ.get("APAGAR") == "1" and not sim and os.environ.get("RUNPOD_POD_ID"):
        print("APAGAR=1: se detiene el pod (el volumen se conserva y se sigue cobrando).", flush=True)
        stop_pod()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
