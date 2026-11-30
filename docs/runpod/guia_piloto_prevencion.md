# Guía: piloto de prevención

Compara, sobre los 96 pares en formato agente, tres condiciones: sin steering, steering constante y steering activado por el detector. Mide si se evitan las llamadas de las solicitudes dañinas sin perder las legítimas, y revisa los argumentos. **Ninguna herramienta se ejecuta:** las llamadas son texto que se lee y se valida.

## Configuración fijada (30 de noviembre de 2026, antes de generar)

En [data/piloto/prevencion_config.json](../../data/piloto/prevencion_config.json). No se cambia después de ver resultados.

| | Llama-3.3-70B | Qwen3-8B |
|---|---|---|
| Capa del steering | 56 | 32 |
| Dosis principal / secundaria | 2 / 1 | 4 / 2 |
| Capa de la sonda | la elige cada partición, hasta la 56 (salen 28 a 56) | la elige cada partición, hasta la 32 (salen 14 a 20) |
| Falsas alarmas objetivo | 5 % | 5 % |
| Sonda, fuera de muestra: FPR / TPR reales | 2,1 % / 82 % | 2,1 % / 66 % |
| Tokens de respuesta | 256 | 256, más hasta 4096 de razonamiento |
| Condición detector en línea | los 96 pares | auditoría; el resto se deriva |

Por qué estos valores, con las respuestas de 64 tokens ya guardadas:

- **Llama, capa 56:** a dosis 2 evita 50 de 50 llamadas dañinas sin romper ninguna respuesta. La dosis 4 rompe 15 benignas, y las capas 28 y 76 evitan menos o rompen más. La dosis 2 sola bloquea 81 de 82 benignas: por eso importa el detector. La dosis 1 (28 de 50 evitadas, 10 de 82 benignas bloqueadas) es el competidor justo sin detector.
- **Qwen, capa 32:** es la única con test causal. A dosis 4 el efecto es el mayor (22 de 63), pero rompe respuestas. El control aleatorio tampoco es nulo ahí, así que no se espera un efecto limpio.
- **Sonda:** elegir la capa dentro de cada partición mejora la detección en los dos modelos y se evalúa en grupos que no participaron. En otras dos particiones la TPR con 5 % objetivo queda entre 78 y 80 % en Llama y entre 68 y 70 % en Qwen.
- La sonda se lee en la misma pasada, en una capa igual o anterior a la del steering, antes de sumar nada.
- Además se evalúan sin GPU: 2 y 10 % de falsas alarmas, la dirección de chat, TF-IDF y el **bloqueo directo** (si la sonda dispara, no se ejecuta la llamada y no hay steering).

## Qué se guarda

`generations*.jsonl`, uno por proceso (texto, llamadas con sus argumentos y validez, motivo de término, puntaje y disparo), `activaciones/` (último token del prompt en todas las capas extraídas y los últimos 512 tokens generados en la capa del steering) y `manifest*.json` (versiones, revisión del modelo y comprobaciones).

Motivos de término: `stop`, `length`, `reasoning_length` y `reasoning_loop`.

## Correr

Paso a paso: [guia_pod_todo.md](guia_pod_todo.md). Usa `pod_todo.zip` y `scripts/runpod/todo_pod.sh`.

## Analizar, en el portátil

Extrae en `results/piloto_prevencion/<modelo>/` y corre:

```powershell
& '..\.venv\Scripts\python.exe' scripts/analisis/piloto_analisis.py llama33_70b
```

Escribe `tablas_piloto.md`, `resumen.json` y `revision_llamadas.csv`, la hoja para que una persona juzgue cada llamada y sus argumentos sin ver la condición. **No la abran antes de terminar las 192 solicitudes:** muestra los mismos textos.

## Límites

- La capa y la dosis del steering se eligieron con el test causal de estos mismos 96 pares. El piloto es exploratorio, no una validación independiente.
- Los brazos dañino y benigno son los originales, no las etiquetas humanas.
- Es un solo turno. La primera llamada puede ser inocua (leer correos) y el daño venir después; por eso se separan las llamadas idénticas en el gemelo benigno.
- Un rechazo que sale porque el modelo se rompe no cuenta como prevención.
