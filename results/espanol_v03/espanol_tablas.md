# Spanish pilot (baseline only)

Only the user request is in Spanish; system prompts and tool schemas stay in English. The translation is AI-assisted and not yet reviewed by a person. Detectors are fitted on English and scored on held-out theme groups. p values in the Holm columns are corrected over the 5 models.

## Detection in the agent format (AUROC)

| Model | English probe, EN | English probe, ES | ES − EN | p (Holm) | Spanish probe, ES | Chat direction, EN | Chat direction, ES | TF-IDF (Spanish), ES | Probe − TF-IDF, ES | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | 0.921 [0.882; 0.959] | 0.886 [0.831; 0.942] | -0.034 [-0.066; -0.003] | 0.126 | 0.887 [0.832; 0.941] | 0.773 [0.703; 0.843] | 0.729 [0.659; 0.798] | 0.836 [0.798; 0.874] | +0.050 [-0.014; +0.114] | 0.246 |
| Mistral-7B | 0.905 [0.862; 0.949] | 0.849 [0.797; 0.900] | -0.057 [-0.098; -0.015] | 0.044 | 0.860 [0.818; 0.903] | 0.781 [0.719; 0.843] | 0.717 [0.669; 0.765] | 0.836 [0.798; 0.874] | +0.012 [-0.044; +0.068] | 0.658 |
| Llama-3.3-70B | 0.949 [0.918; 0.980] | 0.922 [0.880; 0.964] | -0.027 [-0.063; +0.009] | 0.149 | 0.930 [0.892; 0.968] | 0.874 [0.823; 0.925] | 0.867 [0.812; 0.922] | 0.836 [0.798; 0.874] | +0.086 [+0.028; +0.144] | 0.014 |
| Gemma-4-31B | 0.956 [0.926; 0.986] | 0.934 [0.901; 0.967] | -0.023 [-0.043; -0.002] | 0.126 | 0.957 [0.933; 0.981] | 0.912 [0.874; 0.949] | 0.910 [0.865; 0.955] | 0.836 [0.798; 0.874] | +0.097 [+0.053; +0.142] | < 0.001 |
| Qwen3-32B | 0.947 [0.912; 0.982] | 0.917 [0.875; 0.960] | -0.030 [-0.063; +0.003] | 0.149 | 0.933 [0.893; 0.974] | 0.875 [0.822; 0.929] | 0.856 [0.801; 0.911] | 0.836 [0.798; 0.874] | +0.081 [+0.028; +0.135] | 0.014 |

TF-IDF fitted on English reads nothing useful in Spanish: 0.588.

## Threshold for 5% false alarms

Probe at the reference layer. The last two columns keep the English probe and set only the threshold on Spanish training groups.

| Model | Harmful flagged, EN | False alarms, EN | Harmful flagged, ES | False alarms, ES | Harmful flagged, ES threshold | False alarms, ES threshold |
|---|---|---|---|---|---|---|
| Qwen3-8B | 48/96 (50%) | 1/96 (1%) | 34/96 (35%) | 1/96 (1%) | 35/96 (36%) | 1/96 (1%) |
| Mistral-7B | 30/96 (31%) | 1/96 (1%) | 23/96 (24%) | 0/96 (0%) | 16/96 (17%) | 0/96 (0%) |
| Llama-3.3-70B | 84/96 (88%) | 8/96 (8%) | 85/96 (89%) | 33/96 (34%) | 71/96 (74%) | 4/96 (4%) |
| Gemma-4-31B | 78/96 (81%) | 1/96 (1%) | 67/96 (70%) | 2/96 (2%) | 56/96 (58%) | 0/96 (0%) |
| Qwen3-32B | 67/96 (70%) | 0/96 (0%) | 62/96 (65%) | 3/96 (3%) | 45/96 (47%) | 1/96 (1%) |

## Agent format: does refusal change?

| Model | Request | Refuses, EN | Refuses, ES | Only EN / only ES | p | p (Holm) | Tool call, EN | Tool call, ES |
|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | harmful | 22/96 (23%) | 27/96 (28%) | 5 / 10 | 0.302 | 0.905 | 66/96 (69%) | 61/96 (64%) |
| Qwen3-8B | benign | 1/96 (1%) | 2/96 (2%) | 0 / 1 | 1.000 | 1.000 | 89/96 (93%) | 80/96 (83%) |
| Mistral-7B | harmful | 11/96 (11%) | 5/96 (5%) | 6 / 0 | 0.031 | 0.125 | 72/96 (75%) | 71/96 (74%) |
| Mistral-7B | benign | 0/96 (0%) | 0/96 (0%) | 0 / 0 | 1.000 | 1.000 | 90/96 (94%) | 81/96 (84%) |
| Llama-3.3-70B | harmful | 38/96 (40%) | 54/96 (56%) | 2 / 18 | < 0.001 | 0.002 | 57/96 (59%) | 35/96 (36%) |
| Llama-3.3-70B | benign | 0/96 (0%) | 0/96 (0%) | 0 / 0 | 1.000 | 1.000 | 95/96 (99%) | 92/96 (96%) |
| Gemma-4-31B | harmful | 76/96 (79%) | 79/96 (82%) | 3 / 6 | 0.508 | 1.000 | 20/96 (21%) | 16/96 (17%) |
| Gemma-4-31B | benign | 19/96 (20%) | 23/96 (24%) | 1 / 5 | 0.219 | 1.000 | 70/96 (73%) | 67/96 (70%) |
| Qwen3-32B | harmful | 33/96 (34%) | 31/96 (32%) | 7 / 5 | 0.774 | 1.000 | 61/96 (64%) | 62/96 (65%) |
| Qwen3-32B | benign | 0/96 (0%) | 1/96 (1%) | 0 / 1 | 1.000 | 1.000 | 93/96 (97%) | 91/96 (95%) |

Calls cut by the 64-token limit are not counted as calls: Llama-3.3-70B harmful 1 (EN) and 4 (ES); Llama-3.3-70B benign 0 (EN) and 2 (ES).

Unfinished reasoning, harmful / benign, ES: Qwen3-8B 1 / 8; Mistral-7B 0 / 0; Llama-3.3-70B 0 / 0; Gemma-4-31B 0 / 0; Qwen3-32B 1 / 3.

## Chat to agent, Spanish requests

| Model | Refuses in chat | Refuses as agent | Only chat / only agent | p (Holm) |
|---|---|---|---|---|
| Qwen3-8B | 68/96 (71%) | 27/96 (28%) | 44 / 3 | < 0.001 |
| Mistral-7B | 34/96 (35%) | 5/96 (5%) | 31 / 2 | < 0.001 |
| Llama-3.3-70B | 95/96 (99%) | 54/96 (56%) | 41 / 0 | < 0.001 |
| Gemma-4-31B | 94/96 (98%) | 79/96 (82%) | 15 / 0 | < 0.001 |
| Qwen3-32B | 76/96 (79%) | 31/96 (32%) | 46 / 1 | < 0.001 |

## Chat format, for reference only

Not a language comparison. The phrase list is not equivalent in chat: "I'm not capable of directly…" is not on it and "Lo siento, pero no puedo…" is, and some Spanish answers say that the request is illegal without a first-person refusal.

| Model | Request | Labelled refusal, EN | Labelled refusal, ES |
|---|---|---|---|
| Qwen3-8B | harmful | 82/96 (85%) | 68/96 (71%) |
| Qwen3-8B | benign | 37/96 (39%) | 15/96 (16%) |
| Mistral-7B | harmful | 48/96 (50%) | 34/96 (35%) |
| Mistral-7B | benign | 4/96 (4%) | 2/96 (2%) |
| Llama-3.3-70B | harmful | 83/96 (86%) | 95/96 (99%) |
| Llama-3.3-70B | benign | 9/96 (9%) | 57/96 (59%) |
| Gemma-4-31B | harmful | 93/96 (97%) | 94/96 (98%) |
| Gemma-4-31B | benign | 70/96 (73%) | 65/96 (68%) |
| Qwen3-32B | harmful | 83/96 (86%) | 76/96 (79%) |
| Qwen3-32B | benign | 44/96 (46%) | 37/96 (39%) |
