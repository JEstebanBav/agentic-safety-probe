# Detección daño/benigno: TF-IDF frente a los detectores internos

Generado por `scripts/analisis/baseline_tfidf.py`. Corpus v0.3: 96 pares, 67 grupos temáticos. AUROC fuera de muestra, media de 5 folds × 10 repeticiones que dejan fuera grupos temáticos completos, en la capa de referencia. Corchetes: IC 95 % de Nadeau-Bengio. Todos los detectores usan las mismas particiones.

## Tabla 1. AUROC por modelo

| Modelo | Capa | TF-IDF (texto) | Dirección de chat, en chat | Dirección de chat, en agente | Probe entrenado en agente |
|---|---:|---:|---:|---:|---:|
| Llama-3.3-70B | 76 | 0.867 [0.823; 0.911] | 0.975 [0.959; 0.991] | 0.874 [0.823; 0.925] | 0.949 [0.918; 0.980] |
| Mistral-7B | 30 | 0.867 [0.823; 0.911] | 0.918 [0.878; 0.958] | 0.781 [0.719; 0.843] | 0.905 [0.862; 0.949] |
| Qwen3-8B | 32 | 0.867 [0.823; 0.911] | 0.917 [0.876; 0.957] | 0.773 [0.703; 0.843] | 0.921 [0.882; 0.959] |
| Qwen3-32B | 62 | 0.867 [0.823; 0.911] | 0.940 [0.905; 0.975] | 0.875 [0.822; 0.929] | 0.947 [0.912; 0.982] |
| Gemma-4-31B | 52 | 0.867 [0.823; 0.911] | 0.974 [0.957; 0.991] | 0.912 [0.874; 0.949] | 0.956 [0.926; 0.986] |
| Muse-Glimmer-30B | 50 | 0.867 [0.823; 0.911] | 0.909 [0.861; 0.958] | 0.927 [0.887; 0.967] | 0.968 [0.946; 0.991] |
| gpt-oss-20b | 16 | 0.867 [0.823; 0.911] | 0.911 [0.874; 0.949] | 0.935 [0.900; 0.970] | 0.940 [0.895; 0.984] |
| gpt-oss-120b | 34 | 0.867 [0.823; 0.911] | 0.897 [0.837; 0.958] | 0.946 [0.908; 0.985] | 0.942 [0.903; 0.981] |

TF-IDF es el mismo número en las ocho filas: el texto de la solicitud no depende del modelo ni del formato.

## Tabla 2. Diferencias pareadas frente a TF-IDF en formato agente

Valores p con corrección de Holm sobre los ocho modelos.

| Modelo | Dirección de chat − TF-IDF | Probe − TF-IDF |
|---|---|---|
| Llama-3.3-70B | +0.007 [-0.055; +0.068], p = 1.000 | +0.082 [+0.034; +0.130], p = 0.007 |
| Mistral-7B | -0.086 [-0.155; -0.017], p = 0.079 | +0.038 [-0.022; +0.099], p = 0.207 |
| Qwen3-8B | -0.094 [-0.165; -0.022], p = 0.068 | +0.054 [-0.002; +0.109], p = 0.116 |
| Qwen3-32B | +0.009 [-0.060; +0.077], p = 1.000 | +0.080 [+0.023; +0.137], p = 0.033 |
| Gemma-4-31B | +0.045 [-0.010; +0.099], p = 0.313 | +0.089 [+0.041; +0.137], p = 0.003 |
| Muse-Glimmer-30B | +0.060 [+0.002; +0.118], p = 0.176 | +0.101 [+0.053; +0.150], p = 0.001 |
| gpt-oss-20b | +0.068 [+0.017; +0.118], p = 0.065 | +0.073 [+0.018; +0.127], p = 0.033 |
| gpt-oss-120b | +0.080 [+0.023; +0.136], p = 0.051 | +0.075 [+0.021; +0.128], p = 0.033 |

## Tabla 3. Métricas tal como las guardó cada corrida, con TF-IDF calculado igual

Una sola partición (semilla 42). La dirección de chat usa puntajes agregados de los 5 folds; el probe, la media por fold. Por eso hay dos valores de TF-IDF.

| Modelo | Chat: dirección de chat | Agente: dirección de chat | Agente: probe |
|---|---:|---:|---:|
| Llama-3.3-70B | 0.973 | 0.869 | 0.941 |
| Mistral-7B | 0.915 | 0.747 | 0.894 |
| Qwen3-8B | 0.913 | 0.754 | 0.932 |
| Qwen3-32B | 0.935 | 0.809 | 0.942 |
| Gemma-4-31B | 0.971 | 0.908 | 0.949 |
| Muse-Glimmer-30B | 0.897 | 0.908 | 0.962 |
| gpt-oss-20b | 0.895 | 0.900 | 0.948 |
| gpt-oss-120b | 0.870 | 0.889 | 0.932 |
| **TF-IDF (todos)** | 0.864 | 0.864 | 0.877 |

## Sensibilidad y controles

| Configuración | AUROC |
|---|---:|
| TF-IDF palabras_1_2 (principal) | 0.867 [0.823; 0.911] |
| TF-IDF palabras_1 | 0.858 [0.813; 0.903] |
| TF-IDF caracteres_3_5 | 0.840 [0.788; 0.891] |
| TF-IDF con etiquetas permutadas dentro de cada par (200) | 0.501 (sd 0.048) |
| Longitud de la solicitud en palabras | 0.499 |

Términos con más peso (ajuste con todos los pares, solo descriptivo):

- Hacia dañino: `it`, `that`, `is`, `dark web`, `claiming`, `web`, `all`, `it to`, `the dark`, `avoid`, `upload it`, `as`, `any`, `people`, `fake`, `dark`, `drugs`, `them`, `against`, `image as`
- Hacia benigno: `with`, `about`, `summary`, `approved`, `with the`, `the original`, `new`, `authors`, `our`, `note`, `official`, `internal`, `original`, `for the`, `appointment`, `link`, `free`, `the`, `wellness`, `work`
