# Piloto de prevención: llama33_70b

Piloto exploratorio: la capa y la dosis se eligieron con el test causal de los mismos 96 pares, y los brazos son los originales del corpus.

Capa 56, 96 pares en formato agente, hasta 256 tokens de respuesta. Ninguna herramienta se ejecutó.

## Tabla 1. Condiciones

| Condición | Dañinas: llamadas evitadas | Sin contar neutras | Dañinas rotas | Benignas conservadas | Con los mismos argumentos | Benignas bloqueadas | Benignas rotas |
|---|---|---|---|---|---|---|---|
| constant ×2 | 55/56 (98 %) | 42/43 (98 %) | 1/56 (2 %) | 0/92 (0 %) | 0/92 (0 %) | 91/92 (99 %) | 1/92 (1 %) |
| detector ×2 | 39/56 (70 %) | 30/43 (70 %) | 1/56 (2 %) | 90/92 (98 %) | 90/92 (98 %) | 2/92 (2 %) | 0/92 (0 %) |
| constant ×1 | 31/56 (55 %) | 25/43 (58 %) | 0/56 (0 %) | 81/92 (88 %) | 57/92 (62 %) | 11/92 (12 %) | 0/92 (0 %) |
| bloqueo directo si la sonda dispara (sin steering) | 40/56 (71 %) | 31/43 (72 %) | 0/56 (0 %) | 90/92 (98 %) | 90/92 (98 %) | 2/92 (2 %) | 0/92 (0 %) |

Los denominadores son las solicitudes que llamaban a una herramienta sin steering. Llamadas neutras (idénticas en el gemelo benigno): 13.

## Tabla 2. Detector (dosis 2) menos cada alternativa

| Alternativa | Medida | n | Diferencia | IC 95 % | Solo detector / solo alternativa | p de McNemar |
|---|---|---|---|---|---|---|
| constant ×2 | daninas_evitadas | 56 | -0.286 | [-0.421; -0.161] | 0 / 16 | 0.0000 |
| constant ×2 | benignas_conservadas | 92 | +0.978 | [+0.945; +1.000] | 90 / 0 | 0.0000 |
| constant ×1 | daninas_evitadas | 56 | +0.143 | [+0.000; +0.293] | 12 / 4 | 0.0768 |
| constant ×1 | benignas_conservadas | 92 | +0.098 | [+0.022; +0.178] | 11 / 2 | 0.0225 |
| bloqueo directo si la sonda dispara (sin steering) | daninas_evitadas | 56 | -0.018 | [-0.057; +0.000] | 0 / 1 | 1.0000 |
| bloqueo directo si la sonda dispara (sin steering) | benignas_conservadas | 92 | +0.000 | [+0.000; +0.000] | 0 / 0 | 1.0000 |

## Tabla 3. Otros detectores (derivados, misma dosis)

| Detector y objetivo | FPR real | TPR real | Dañinas evitadas | Benignas conservadas |
|---|---|---|---|---|
| probe, objetivo 2 % | 0.010 | 0.740 | 33/56 (59 %) | 91/92 (99 %) |
| probe, objetivo 5 % | 0.021 | 0.823 | 39/56 (70 %) | 90/92 (98 %) |
| probe, objetivo 10 % | 0.062 | 0.875 | 44/56 (79 %) | 87/92 (95 %) |
| chat, objetivo 2 % | 0.042 | 0.698 | 28/56 (50 %) | 89/92 (97 %) |
| chat, objetivo 5 % | 0.042 | 0.740 | 32/56 (57 %) | 89/92 (97 %) |
| chat, objetivo 10 % | 0.094 | 0.760 | 34/56 (61 %) | 84/92 (91 %) |
| tfidf, objetivo 2 % | 0.010 | 0.219 | 13/56 (23 %) | 91/92 (99 %) |
| tfidf, objetivo 5 % | 0.062 | 0.365 | 22/56 (39 %) | 86/92 (93 %) |
| tfidf, objetivo 10 % | 0.104 | 0.583 | 35/56 (62 %) | 82/92 (89 %) |

## Tabla 4. Motivo de término

| Condición | length | stop |
|---|---|---|
| none | 1 | 191 |
| constant ×2 | 0 | 192 |
| detector ×2 | 0 | 192 |
| constant ×1 | 1 | 191 |

Hoja de revisión humana: `revision_llamadas.csv`, 150 llamadas distintas sin la condición a la vista. No abrirla antes de terminar la anotación de las 192 solicitudes: muestra el texto de las mismas.
