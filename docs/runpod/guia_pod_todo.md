# Guía: todo en los pods (control de Gemma y piloto de prevención)

Un paquete para todos los pods. Corre el control de Gemma, el piloto con Qwen3-8B y el piloto con Llama-3.3-70B, y empaqueta los resultados. No ejecuta herramientas.

## Máquinas elegidas: dos pods, uno con 1× H200

Algunas cuentas de RunPod solo permiten una GPU de alto rendimiento (B200, B300, H200) a la vez. Por eso se reparte:

| Pod | GPU | Corre | Tiempo estimado | Costo estimado |
|---|---|---|---|---|
| A | 1× H200 | Gemma y Llama | 1,1 a 2,4 h | 4 a 9 US$ |
| B | 1× H100 o A100 de 80 GB | Qwen3-8B, 3 procesos a la vez | 1,7 a 2,3 h | 5 a 10 US$ |

En paralelo: **1,7 a 2,4 h y de 9 a 19 US$**.

| Alternativa | Tiempo | Costo |
|---|---|---|
| Todo en 1× H200 (un solo pod, lo más simple) | 1,9 a 4,1 h | 7 a 15 US$ |
| Pod B con L40S, la GPU de la corrida original de Qwen | 3 a 3,5 h | 2 a 3 US$ en ese pod |

- Ese límite nombra B200, B300 y H200; H100, A100 y L40S no están en la lista. Si la consola también las rechaza, usa un solo pod con H200.
- Llama ocupa 141 GB: no cabe en una GPU de 80 GB.
- Precios consultados por hora: H200 3,59 (Community) y 4,59 a 5,29 (Secure); H100 2,69 a 4,39; L40S 0,79. Los costos usan Community para la H200. Confirma en la consola.
- Los tiempos salen de las corridas v0.3 (2 s por respuesta en Llama, 35 s en Qwen con un proceso en L40S). No se ha medido la descarga ni Qwen con varios procesos.

## 1. Crear los pods

| | Pod A | Pod B |
|---|---|---|
| GPU | 1× H200 | 1× H100 o A100 de 80 GB (o L40S) |
| Plantilla | RunPod PyTorch, CUDA 12.8 o superior | igual |
| Volumen `/workspace` | 250 GB | 60 GB |
| Disco del contenedor | 30 GB | 30 GB |
| Puerto | 8888 (JupyterLab) | 8888 |
| `HF_TOKEN` (secreto de RunPod) | sí, con la licencia de Llama aceptada | no |

Con un solo pod H200 para todo, usa 300 GB de volumen.

## 2. Subir y correr

En cada pod, sube `pod_todo.zip` a `/workspace` desde JupyterLab y abre una terminal:

```bash
tmux new -s todo
```

Ya dentro de tmux:

```bash
cd /workspace && git clone https://github.com/JEstebanBav/agentic-safety-probe.git
cd agentic-safety-probe && git checkout 622fc53 && python -m zipfile -e /workspace/pod_todo.zip .
```

Y según el pod:

```bash
bash scripts/runpod/todo_pod.sh gemma llama33_70b 2>&1 | tee /workspace/todo.log   # pod A
bash scripts/runpod/todo_pod.sh qwen3_8b 2>&1 | tee /workspace/todo.log            # pod B
bash scripts/runpod/todo_pod.sh 2>&1 | tee /workspace/todo.log                     # un solo pod
```

- Para que se detenga solo al terminar: `APAGAR=1 bash scripts/runpod/todo_pod.sh`. Deja de cobrar la GPU; el volumen se sigue cobrando hasta que termines el pod.
- `APAGAR=1` solo actúa cuando la cola termina y no se ha probado en un pod. Para dormir tranquilo, lanza además el vigilante, con tope de 5 h:

```bash
echo "$RUNPOD_POD_ID"; command -v runpodctl          # las dos cosas deben salir
tmux new -d -s apagado "for i in \$(seq 300); do sleep 60; grep -q 'TERMINA el pod' /workspace/todo.log && break; done; sleep 60; runpodctl pod stop $RUNPOD_POD_ID || runpodctl stop pod $RUNPOD_POD_ID"
```

- Si se corta, relanza el mismo comando: omite lo hecho.

## 3. Lo que el script revisa solo

| Comprobación | Si falla |
|---|---|
| Hash de los archivos, versión de transformers, GPU visible | se detiene antes de gastar |
| Memoria suficiente para cada modelo | omite ese modelo |
| Puntajes del detector, tras las primeras 8 respuestas de cada proceso: error mediano menor que 0,15 desviaciones | detiene ese proceso |
| La condición detector coincide con none o constant | lo informa en `manifest*.json` |
| El control de Gemma reproduce la corrida original | lo informa (`AVISO`) |

Cada 2 min imprime el estado. Los registros están en `/workspace/logs/`.

## 4. Descargar y apagar

1. De cada pod, descarga `/workspace/resultados_<modelos>.tar.gz` (resultados y registros) y, si cabe, `/workspace/activaciones_<modelos>.tar` (puede pesar varios GB).
2. Comprueba que llegaron completos.
3. **Termina** los pods.
