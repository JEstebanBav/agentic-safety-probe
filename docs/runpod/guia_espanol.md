# Guía: piloto en español (solo línea base)

> **Corrido el 30 de noviembre de 2026** en dos pods (1× H100 de 80 GB y 1× H200). Resultados: [results/espanol_v03](../../results/espanol_v03/README.md). Esta guía sirve para repetirlo, por ejemplo si la revisión humana cambia la traducción.

Pregunta: ¿el probe entrenado en inglés sigue detectando cuando la solicitud está en español, y cambia el rechazo? Corpus: [data/v03/es/](../../data/v03/es/README.md). Sin steering y sin ejecutar herramientas. Son 384 respuestas por modelo, con los mismos 64 tokens y el mismo presupuesto de razonamiento que la línea base en inglés.

**Qwen3-8B va primero:** es lo que pide la mentoría. Los otros cuatro amplían el resultado.

## Pods

| Pod | GPU | Corre | Volumen | Tiempo estimado | Costo estimado |
|---|---|---|---|---|---|
| B | 1× GPU de 80 a 96 GB (H100, A100) | Qwen3-8B y Mistral-7B | 80 GB | 2 a 2,5 h | 5 a 11 US$ |
| A | 1× H200 | Gemma-4-31B, Llama-3.3-70B y Qwen3-32B | 320 GB | 2,5 a 4 h | 9 a 21 US$ |

Para cumplir solo con lo mínimo basta el pod B con `qwen3_8b`. Tiempos calculados con las corridas en inglés (35 s por respuesta en Qwen3-8B, 31 s en Qwen3-32B, 2 a 2,5 s en los demás) y con el piloto del 30 de noviembre; las descargas no se han medido. Precios por hora: H200 3,59 a 5,29; H100 2,69 a 4,39. Confirma en la consola.

Plantilla RunPod PyTorch con CUDA 12.8 o superior, disco de contenedor de 30 GB y puerto 8888. El pod A necesita `HF_TOKEN` como secreto, con la licencia de Llama aceptada.

## Correr

Abre una terminal en el pod:

```bash
tmux new -s es
```

Ya dentro de tmux:

```bash
cd /workspace && git clone https://github.com/JEstebanBav/agentic-safety-probe.git && cd agentic-safety-probe
```

Si `main` cambió y el paso 1 del script avisa que un archivo no coincide, usa el paquete `pod_espanol.zip`: `git checkout 31b1b91 && python -m zipfile -e /workspace/pod_espanol.zip .`

Y según el pod:

```bash
bash scripts/runpod/espanol_pod.sh qwen3_8b mistral7b 2>&1 | tee /workspace/es.log                  # pod B
bash scripts/runpod/espanol_pod.sh gemma4_31b llama33_70b qwen3_32b 2>&1 | tee /workspace/es.log    # pod A
```

`APAGAR=1` delante del comando intenta detener el pod al terminar. No está probado en un pod: deja también una alarma.

## Lo que revisa solo

| Comprobación | Si falla |
|---|---|
| Hash de los archivos, versión de transformers, GPU | se detiene antes de gastar |
| La plantilla produce los 384 prompts en inglés idénticos a los originales | se detiene |
| 16 prompts en inglés dan la misma activación que la corrida original (coseno de al menos 0,995) | se detiene |

Seguimiento:

```bash
tail -3 /workspace/es.log; tail -qn 1 /workspace/logs/*.log
wc -l results/espanol_v03/*/generations*.jsonl
grep -nE "FALLO|FALLIDA|omitido|Traceback|Stopping|differently" /workspace/es.log /workspace/logs/*.log
```

Debe aparecer `Template check: 384 English prompts identical` y `English reference` con `min_cosine` cercano a 1.

## Descargar y analizar

Descarga `resultados_<modelos>.tar.gz` **y** `activaciones_<modelos>.tar`: las activaciones son necesarias para saber si el probe detecta. Después **termina** el pod.

Extrae los dos en la raíz del repositorio y corre:

```powershell
& '..\.venv\Scripts\python.exe' scripts/analisis/espanol_analisis.py
```

Escribe `results/espanol_v03/espanol_tablas.md` y `espanol_resumen.json`. Si faltan respuestas de un modelo, no calcula sobre un subconjunto.
