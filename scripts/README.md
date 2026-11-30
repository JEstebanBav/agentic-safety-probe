# Scripts

Todos se ejecutan desde la raíz del repositorio, por ejemplo `python scripts/analisis/ver_pares.py`.

| Carpeta | Contenido |
|---|---|
| `runpod/` | Corridas en GPU: `espanol_pod.sh`, `cola_es.py` y `espanol_baseline.py` (piloto en español), `todo_pod.sh`, `cola_pod.py`, `control_gemma.py` y `piloto_prevencion.py` (control de Gemma y piloto de prevención), `cola_v03.sh` (las 10 corridas del corpus v0.3, por máquina), `run_modelo_v03.sh` (una corrida v0.3), `run_modelo.sh` (base), `cola.sh` (varias corridas seguidas), `resume_pod.sh` y `runpod_setup.sh` (entorno del pod), `estado.sh` (estado del pod). |
| `analisis/` | Sin GPU: `check_token_budget.py` (antes de alquilar), `validate_corrections.py` (verifica los estimadores), `generar_fichas.py` (fichas e índice de resultados), `comparar.py`, `bootstrap_delta_p.py`, `reanalisis_observaciones.py`, `tabla_cap4.py`, `ver_pares.py`, `baseline_tfidf.py` (línea base de texto frente a los detectores internos), `diagnostico_control_aleatorio.py` (validez del control del test causal), `piloto_detectores.py`, `piloto_analisis.py` y `exportar_anonimo.py` (piloto de prevención), `espanol_referencia.py` y `espanol_analisis.py` (piloto en español). |
| `paper/` | `proposal_tables.py` (tablas y embudo de la propuesta y del README, con `--check`); construcción y validación del artículo y la presentación. |
| `week1/` | Auditoría, acuerdo entre anotadores, reclasificación y traducción de la semana 1. |
| `anotacion/` | `acuerdo_piloto_v03.py`: acuerdo del piloto de 30 solicitudes. |
| `diagnostico/` | Diagnósticos puntuales de corridas anteriores. |
