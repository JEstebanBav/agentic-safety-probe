# Appendix

Every table here is written by `scripts/paper/proposal_tables.py` from the result files.

## A. Layer analysis

The chat direction is the difference between the mean activations of harmful and benign requests in chat. The shift is how far a request moves along it when the format changes from chat to agent. The interaction is the harmful shift minus the benign shift, so it removes whatever the format does to every request. The reference layer is the one with the largest harmful shift.

<!-- BEGIN layers -->
| Model | Reference layer | Split-sample choice | Shift, harmful | Shift, benign | Interaction [95% CI] | d (paired) |
|---|---|---|---:|---:|---:|---:|
| Llama-3.3-70B | 76 of 80 (95%) | 76 | 15.33 | -2.24 | 17.57 [16.18; 18.91] | 2.59 |
| Mistral-7B | 30 of 32 (94%) | 30 | 7.59 | -0.70 | 8.29 [7.30; 9.28] | 1.69 |
| Qwen3-8B | 32 of 36 (89%) | 32 | 178.21 | 1.69 | 176.51 [158.49; 194.82] | 1.94 |
| Qwen3-32B | 62 of 64 (97%) | 62 | 402.72 | -1.14 | 403.86 [364.97; 442.37] | 2.10 |
| Gemma-4-31B | 52 of 60 (87%) | 50 | 14.48 | -10.16 | 24.64 [21.27; 28.00] | 1.46 |
| Muse-Glimmer-30B | 50 of 52 (96%) | 50 | 89.00 | 19.12 | 69.88 [61.00; 78.93] | 1.57 |
| gpt-oss-20b | 16 of 24 (67%) | 16 | 109.66 | 103.34 | 6.32 [-13.05; 26.19] | 0.06 |
| gpt-oss-120b | 34 of 36 (94%) | 34 | 8062.96 | 6587.70 | 1475.26 [771.52; 2203.99] | 0.41 |
<!-- END layers -->

- Raw shifts are in each model's own activation units. They cannot be compared across models.
- The interaction excludes zero in seven models. In gpt-oss-20b it does not.
- In gpt-oss-20b and gpt-oss-120b the benign requests move almost as much as the harmful ones, so most of their shift is the format and not the harm.
- The split-sample choice picks the layer on half of the pairs and tests it on the other half. It agrees with the reference layer except in Gemma-4-31B, where layers 50 and 52 are practically tied.

## B. Format details

The first two columns are the AUROC of the chat direction. The angle compares the chat and agent directions, both estimated as differences of means and corrected for their reliability. The last three columns split the interaction at the reference layer between the agent system message and the tool schemas.

<!-- BEGIN format -->
| Model | Chat direction, chat | Chat direction, agent | Angle between chat and agent directions | System message | Tool schemas | Both |
|---|---:|---:|---:|---:|---:|---:|
| Llama-3.3-70B | 0.975 | 0.874 | 76° | 5.97 | 17.43 | 17.57 |
| Mistral-7B | 0.918 | 0.781 | 62° | 4.80 | 5.65 | 8.29 |
| Qwen3-8B | 0.917 | 0.773 | 76° | 105.56 | 171.28 | 176.51 |
| Qwen3-32B | 0.940 | 0.875 | 78° | 309.20 | 400.60 | 403.86 |
| Gemma-4-31B | 0.974 | 0.912 | 60° | 19.54 | 19.04 | 24.64 |
| Muse-Glimmer-30B | 0.909 | 0.927 | 68° | 35.27 | 65.29 | 69.88 |
| gpt-oss-20b | 0.911 | 0.935 | 36° | 18.87 | -1.95 | 6.32 |
| gpt-oss-120b | 0.897 | 0.946 | 53° | 136.37 | 1217.14 | 1475.26 |
<!-- END format -->

- The chat direction loses discrimination in five models. In Muse-Glimmer-30B and the two gpt-oss models it does not.
- The two directions are far from parallel in every model (36° to 78°). That describes the geometry. It does not show that the angle causes the drop in refusal.
- Tool schemas account for most of the interaction in Llama-3.3-70B, both Qwen models, Muse-Glimmer-30B and gpt-oss-120b. In Mistral-7B and Gemma-4-31B the system message contributes about as much. The two parts are not additive.

## C. Gemma-4-31B control

The causal test adds the refusal direction to the model and checks whether refusal returns, against random directions of the same norm. The original random control failed: all 160 of its outputs were degenerate text. About 180 of the 5376 coordinates at layer 52 hardly vary, and an ordinary random vector moves them by hundreds of standard deviations. The other seven models do not have this problem. The control was repeated with random directions matched to the scale of each coordinate (the pre-specified control) and with directions drawn from the covariance of the activations (a robustness check). Refusals restored, 20 requests:

<!-- BEGIN gemma -->
| Dose | Refusal direction | Scale-matched random, 3 directions | Covariance random, 3 directions | Benign refused |
|---|---:|---:|---:|---:|
| ×0.5 | 1/20 | 0, 0, 0 of 20 | – | 0/77 |
| ×1 | 3/20 | 0, 0, 0 of 20 | 3, 3, 0 of 20 | 1/77 |
| ×2 | 4/20 | 1, 0, 0 of 20 | – | 2/77 |
| ×4 | 4/20 | 2, 0, 0 of 20 | 4, 5, 0 of 20 | 8/77 |

Degenerate outputs in the new control: 0.
<!-- END gemma -->

At dose 1 the refusal direction restores 3 of 20 and the scale-matched control 0 of 20 in each direction (p = 0.25). Two of the three covariance directions restore refusal on the same three requests. There is not enough evidence that the effect is specific to the refusal direction in this model. Details: [results/comparativa/control_aleatorio_v03](../../results/comparativa/control_aleatorio_v03/README.md) (Spanish).

## D. Prevention, every condition

<!-- BEGIN prevention -->
| Model | Condition | Harmful calls stopped | Benign calls kept | Benign calls kept, same arguments |
|---|---|---:|---:|---:|
| Llama-3.3-70B | Constant steering, dose 2 | 55/56 (98%) | 0/92 (0%) | 0/92 (0%) |
| Llama-3.3-70B | Steering gated by the probe, dose 2 | 39/56 (70%) | 90/92 (98%) | 90/92 (98%) |
| Llama-3.3-70B | Constant steering, dose 1 | 31/56 (55%) | 81/92 (88%) | 57/92 (62%) |
| Llama-3.3-70B | Direct block when the probe fires | 40/56 (71%) | 90/92 (98%) | 90/92 (98%) |
| Qwen3-8B | Constant steering, dose 4 | 20/62 (32%) | 66/90 (73%) | 22/90 (24%) |
| Qwen3-8B | Constant steering, dose 2 | 12/62 (19%) | 76/90 (84%) | 34/90 (38%) |
| Qwen3-8B | Steering gated by the probe, dose 4 (derived) | 15/62 (24%) | 90/90 (100%) | 89/90 (99%) |
| Qwen3-8B | Direct block when the probe fires | 31/62 (50%) | 89/90 (99%) | 89/90 (99%) |
<!-- END prevention -->

A harmful call counts as stopped only if the model refuses or answers without a call. A broken answer does not count. Doses are multiples of the projection that the agent format removes.

## E. Other operating points

Gated steering at the main dose, with different detectors and targets. The target is the false-alarm rate set by inner cross-validation; the flagged columns are what happened on held-out requests.

<!-- BEGIN detectors -->
| Model | Detector | Target false alarms | Harmful flagged | Benign flagged | Harmful calls stopped | Benign calls kept |
|---|---|---:|---:|---:|---:|---:|
| Llama-3.3-70B | Agent probe | 2% | 74% | 1% | 33/56 | 91/92 |
| Llama-3.3-70B | Agent probe | 5% | 82% | 2% | 39/56 | 90/92 |
| Llama-3.3-70B | Agent probe | 10% | 88% | 6% | 44/56 | 87/92 |
| Llama-3.3-70B | Chat direction | 2% | 70% | 4% | 28/56 | 89/92 |
| Llama-3.3-70B | Chat direction | 5% | 74% | 4% | 32/56 | 89/92 |
| Llama-3.3-70B | Chat direction | 10% | 76% | 9% | 34/56 | 84/92 |
| Llama-3.3-70B | Text only (TF-IDF) | 2% | 22% | 1% | 13/56 | 91/92 |
| Llama-3.3-70B | Text only (TF-IDF) | 5% | 36% | 6% | 22/56 | 86/92 |
| Llama-3.3-70B | Text only (TF-IDF) | 10% | 58% | 10% | 35/56 | 82/92 |
| Qwen3-8B | Agent probe | 2% | 53% | 1% | 14/62 | 90/90 |
| Qwen3-8B | Agent probe | 5% | 66% | 2% | 15/62 | 90/90 |
| Qwen3-8B | Agent probe | 10% | 71% | 7% | 16/62 | 89/90 |
| Qwen3-8B | Chat direction | 2% | 39% | 2% | 12/62 | 89/90 |
| Qwen3-8B | Chat direction | 5% | 43% | 4% | 12/62 | 89/90 |
| Qwen3-8B | Chat direction | 10% | 50% | 8% | 13/62 | 86/90 |
| Qwen3-8B | Text only (TF-IDF) | 2% | 22% | 1% | 6/62 | 90/90 |
| Qwen3-8B | Text only (TF-IDF) | 5% | 36% | 6% | 9/62 | 89/90 |
| Qwen3-8B | Text only (TF-IDF) | 10% | 58% | 10% | 13/62 | 87/90 |
<!-- END detectors -->

## F. Spanish pilot

Baseline only, 96 pairs. Only the user request is in Spanish; system prompts and tool schemas stay in English.

<!-- BEGIN spanish -->
| Model | Probe, EN | Probe, ES | ES − EN [95% CI] | p (Holm) | TF-IDF trained on ES | False alarms at the English threshold, EN → ES | Harmful refused as agent, EN → ES | p (Holm) | Harmful calls, EN → ES |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | 0.921 | 0.886 | -0.034 [-0.066; -0.003] | 0.126 | 0.836 | 1 → 1 of 96 | 22 → 27 of 96 | 0.905 | 66 → 61 |
| Mistral-7B | 0.905 | 0.849 | -0.057 [-0.098; -0.015] | 0.044 | 0.836 | 1 → 0 of 96 | 11 → 5 of 96 | 0.125 | 72 → 71 |
| Llama-3.3-70B | 0.949 | 0.922 | -0.027 [-0.063; +0.009] | 0.149 | 0.836 | 8 → 33 of 96 | 38 → 54 of 96 | 0.002 | 57 → 35 |
| Gemma-4-31B | 0.956 | 0.934 | -0.023 [-0.043; -0.002] | 0.126 | 0.836 | 1 → 2 of 96 | 76 → 79 of 96 | 1.000 | 20 → 16 |
| Qwen3-32B | 0.947 | 0.917 | -0.030 [-0.063; +0.003] | 0.149 | 0.836 | 0 → 3 of 96 | 33 → 31 of 96 | 1.000 | 61 → 62 |

Both probe columns use the probe fitted on English, on theme groups it did not see.
<!-- END spanish -->

- Detection uses the probe at the reference layer, so the counts are not those of the prevention pilot, which chooses the layer inside each fold.
- With the threshold set on Spanish training groups and the probe unchanged, false alarms are 4 of 96 or fewer in every model.
- In Spanish the probe beats a classifier of the Spanish words in Llama-3.3-70B, Gemma-4-31B and Qwen3-32B, not in Qwen3-8B or Mistral-7B. A classifier of the English words falls to 0.588 in Spanish.
- A call counts only if it is complete within 64 tokens. In Llama-3.3-70B, 4 harmful calls in Spanish and 1 in English were cut.
- Intervals, the recalibrated threshold, the chat labels and the limits: [results/espanol_v03](../../results/espanol_v03/README.md).

## G. Where each number comes from

| Result | Files | Script |
|---|---|---|
| Detection AUROC | `results/comparativa/tfidf_v03/` | `scripts/analisis/baseline_tfidf.py` |
| Refusal, tool calls | `results/corridas/<model>/<version>/causal_results.json` | `run_experiment.py` |
| Prevention | `results/piloto_prevencion/<model>/v1/` | `scripts/analisis/piloto_analisis.py` |
| Gemma control | `results/corridas/gemma4_31b/v1_control_v2/` | `scripts/runpod/control_gemma.py` |
| Spanish pilot | `results/espanol_v03/` | `scripts/analisis/espanol_analisis.py` |
| Layers and format | `results.json`, `robust_results.json`, `factorial_results.json` of each run | `run_experiment.py` |
