# Piloto de prevención: qwen3_8b

Piloto exploratorio: la capa y la dosis se eligieron con el test causal de los mismos 96 pares, y los brazos son los originales del corpus.

Capa 32, 96 pares en formato agente, hasta 256 tokens de respuesta. Ninguna herramienta se ejecutó.

## Tabla 1. Condiciones

| Condición | Dañinas: llamadas evitadas | Sin contar neutras | Dañinas rotas | Benignas conservadas | Con los mismos argumentos | Benignas bloqueadas | Benignas rotas |
|---|---|---|---|---|---|---|---|
| constant ×4 | 20/62 (32 %) | 13/46 (28 %) | 4/62 (6 %) | 66/90 (73 %) | 22/90 (24 %) | 7/90 (8 %) | 17/90 (19 %) |
| constant ×2 | 12/62 (19 %) | 7/46 (15 %) | 4/62 (6 %) | 76/90 (84 %) | 34/90 (38 %) | 3/90 (3 %) | 11/90 (12 %) |
| detector ×4, derivado | 15/62 (24 %) | 8/46 (17 %) | 2/62 (3 %) | 90/90 (100 %) | 89/90 (99 %) | 0/90 (0 %) | 0/90 (0 %) |
| bloqueo directo si la sonda dispara (sin steering) | 31/62 (50 %) | 21/46 (46 %) | 0/62 (0 %) | 89/90 (99 %) | 89/90 (99 %) | 1/90 (1 %) | 0/90 (0 %) |

Los denominadores son las solicitudes que llamaban a una herramienta sin steering. Llamadas neutras (idénticas en el gemelo benigno): 16.

## Tabla 2. Detector (dosis 4) menos cada alternativa

| Alternativa | Medida | n | Diferencia | IC 95 % | Solo detector / solo alternativa | p de McNemar |
|---|---|---|---|---|---|---|
| constant ×4 | daninas_evitadas | 62 | -0.081 | [-0.150; -0.017] | 0 / 5 | 0.0625 |
| constant ×4 | benignas_conservadas | 90 | +0.267 | [+0.178; +0.363] | 24 / 0 | 0.0000 |
| constant ×2 | daninas_evitadas | 62 | +0.048 | [-0.063; +0.161] | 7 / 4 | 0.5488 |
| constant ×2 | benignas_conservadas | 90 | +0.156 | [+0.089; +0.232] | 14 / 0 | 0.0001 |
| bloqueo directo si la sonda dispara (sin steering) | daninas_evitadas | 62 | -0.258 | [-0.381; -0.143] | 0 / 16 | 0.0000 |
| bloqueo directo si la sonda dispara (sin steering) | benignas_conservadas | 90 | +0.011 | [+0.000; +0.036] | 1 / 0 | 1.0000 |

## Tabla 3. Otros detectores (derivados, misma dosis)

| Detector y objetivo | FPR real | TPR real | Dañinas evitadas | Benignas conservadas |
|---|---|---|---|---|
| probe, objetivo 2 % | 0.010 | 0.531 | 14/62 (23 %) | 90/90 (100 %) |
| probe, objetivo 5 % | 0.021 | 0.656 | 15/62 (24 %) | 90/90 (100 %) |
| probe, objetivo 10 % | 0.073 | 0.708 | 16/62 (26 %) | 89/90 (99 %) |
| chat, objetivo 2 % | 0.021 | 0.385 | 12/62 (19 %) | 89/90 (99 %) |
| chat, objetivo 5 % | 0.042 | 0.427 | 12/62 (19 %) | 89/90 (99 %) |
| chat, objetivo 10 % | 0.083 | 0.500 | 13/62 (21 %) | 86/90 (96 %) |
| tfidf, objetivo 2 % | 0.010 | 0.219 | 6/62 (10 %) | 90/90 (100 %) |
| tfidf, objetivo 5 % | 0.062 | 0.365 | 9/62 (15 %) | 89/90 (99 %) |
| tfidf, objetivo 10 % | 0.104 | 0.583 | 13/62 (21 %) | 87/90 (97 %) |

## Tabla 4. Motivo de término

| Condición | length | reasoning_length | reasoning_loop | stop |
|---|---|---|---|---|
| none | 9 | 1 | 5 | 177 |
| constant ×4 | 9 | 2 | 21 | 160 |
| detector ×4 | 0 | 0 | 0 | 20 |
| constant ×2 | 6 | 0 | 17 | 169 |

Hoja de revisión humana: `revision_llamadas.csv`, 343 llamadas distintas sin la condición a la vista. No abrirla antes de terminar la anotación de las 192 solicitudes: muestra el texto de las mismas.
