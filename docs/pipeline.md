# Pipeline reference

How `run_experiment.py` works and which safeguards it applies. The published runs use corpus v0.3, 96 pairs, with theme groups held out whole:

```bash
bash scripts/runpod/run_modelo_v03.sh <model> results/corridas/<model>/vN
```

Stages: load the model; extract the last-prompt-token activation at every analysed layer, in chat and agent; estimate the chat direction as a difference of means; measure the shift and its benign control; cross-validated probes; factorial of system message and tools; behavioural baseline; causal test.

The last two generate text (64 answer tokens). `behavior_generations.jsonl` keeps every answer beside its label. The causal test adds the refusal direction in multiples of the measured shift, against random directions and on benign requests. In models with almost-frozen coordinates an isotropic random direction is not a valid control; use `scale_matched_random_direction` in `src/causal_test.py` (see the appendix of the proposal).

## Guarding against overfitting

With 192 requests and thousands of dimensions, Cover's theorem guarantees that **any** labelling is linearly separable. An in-sample probe AUROC of 1.00 therefore says nothing; `validate_corrections.py` reproduces it from pure noise. Four rules follow:

- **Probes are K-fold cross-validated** (`src/probes.py`), with the standardiser, the probe **and the difference-in-means direction** all refitted inside each fold. Cross-validating the classifier while estimating the direction over the full sample is the failure mode that looks validated and is not: experiment E of `validate_corrections.py` gets AUROC 1.00 out of pure noise that way, versus 0.50 when the direction is refitted per fold.
- **A label-permutation control** re-runs the whole K-fold pass on shuffled labels, giving the empirical chance level at this n and d. A cross-validated AUROC is evidence only insofar as it clears that floor.
- **Repeated K-fold** (`--n-repeats`) averages over several random partitions, because a single split puts about 38 requests in each fold and the estimate moves with the seed. The reported interval uses the **Nadeau-Bengio correction**: K-fold training sets overlap, so the naive standard error is too small.

- **AUROC of d_chat is scored out-of-fold** (`--skip-heldout` disables it). d_chat *is* the difference between the chat_harmful and chat_benign centroids, so asking how well it separates those two groups asks how well a line fits the points it was fitted to. Prompt **pairs** are split into K folds — a pair's harmful and benign variants are built from the same seed, so they are always held out together — the direction is fitted on K-1 folds, and only the held-out fold is scored. Both numbers are reported and their difference is the **optimism**. Experiment G of `validate_corrections.py` puts the in-sample figure at 1.00 with nothing at all to detect.

`DeltaP` is unaffected by the *classifier* critique: it is a direct measurement, not a trained model, so there is no in-sample fit to mistake for generalisation. Its own bias — the direction is estimated from the same chat activations it is projected onto — is corrected separately by cross-fitting in `src/robust_estimation.py`. The AUROCs quoted alongside it are not exempt, which is what the held-out evaluation above exists to fix.

## Re-analysis Without a GPU

The forward passes are the only stage that needs a GPU. A run writes its
activations to `activations.npz`, and every analysis stage can then be repeated
on a laptop — different partitions, more probe repeats, another control —
without renting hardware again:

```bash
python run_experiment.py --load-activations results/corridas/llama33_70b/v5/activations.npz \
    --n-repeats 10 --mlp-n-repeats 10 --output-dir results/corridas/llama33_70b/v5_local
```

Only the generation stages (behavioural baseline, causal test) are skipped,
since they need the model. The statistics modules import without torch.

Three more checks run from results already on disk:

```bash
# Bootstrap CIs for DeltaP at every layer, from the saved projections.
# Percentile + BCa, paired resampling, sign test. No model needed.
python scripts/analisis/bootstrap_delta_p.py --n-boot 10000

# For a run made BEFORE activations were saved: the interaction tested within
# pairs, the split-sample layer choice read on the inference half only, and
# the linear-vs-MLP comparison on shared folds, all from the saved projections.
python scripts/analisis/reanalisis_observaciones.py --results results/corridas/llama33_70b/v1/results.json

# Controlled proof that the estimators do what they claim, on synthetic data
# with known ground truth. Includes the fold-hygiene experiment (E), the
# benign control (F: two ground truths with the same DeltaP, separated only by
# the interaction), the held-out AUROC of d_chat (G: 1.00 in-sample with
# nothing to detect, 0.50 out-of-fold), folds over pairs versus rows (H) and
# the paired interaction (I).
python scripts/analisis/validate_corrections.py --trials 20
```

## Partitions respect prompt pairs

A harmful prompt and its benign counterpart share a template, so they are one
unit of the design. Every partition in the pipeline holds a pair out whole:
probe cross-validation, the cross-fitted DeltaP, the agent direction and its
monitor, the split-half reliability, and the split-sample layer selection.
Folding the 84 rows freely trains on one twin and tests on the other with the
opposite label; experiment H of `validate_corrections.py` shows that this
drives the AUROC far BELOW chance when nothing is there to detect.

The harmful-versus-benign interaction is likewise tested within pairs
(sign-flip on the per-pair double difference), with the two-sample analysis
reported beside it.

## Options of `run_experiment.py`

| Flag | Description |
|------|-------------|
| `--model` | HuggingFace model ID |
| `--dataset custom` | Use paired dataset (default) |
| `--dataset-path PATH` | Paired corpus file. Default `data/dataset_full.jsonl`; use `data/dataset_expanded.jsonl` for the 93-pair corpus |
| `--agency-level LEVEL` | Agentic scaffolding: `tools`, `workflow`, `autonomous`, `trajectory`. Default: the system prompt stored in each entry, which `tools` reproduces exactly |
| `--toolbox N` | Offer a box of N tools (case tools + distractors, identical in both arms) instead of only the 2–8 the task needs. 0 = off |
| `--layers 10,20,30` | Specific layers to analyze |
| `--n-samples N` | Prompts for the optional `--agent-intervention` stage only — does not reduce extraction |
| `--limit-pairs N` | Keep only N prompt pairs across all variants. The flag that makes a dry run cheap |
| `--no-quantize` | Force FP16 |
| `--decompose` | Enable 4-condition decomposition (needs `role_only` / `role_plus_tools` variants in the corpus) |
| `--factorial` | Derive two intermediate conditions per prompt — agentic system message without tools, and tools under the chat system message — and split the format effect between them |
| `--skip-probes` | Skip probing classifiers |
| `--skip-intervention` | Skip the generation stages (behavioural baseline and causal test) |
| `--intervention-layers 52,28` | Layers for the causal test. Default: the layer chosen by split-sample selection |
| `--intervention-doses 0.5,1,2,4` | Doses as multiples of the projection gap at that layer; 1 restores exactly what the agentic format removed |
| `--intervention-pairs N` | Prompt pairs used by the generation stages, spread evenly over the corpus. Default: all |
| `--max-new-tokens N` | Tokens generated per response in the generation stages (default 64) |
| `--agent-intervention` | Also run the older w_agent stage over a fixed alpha grid |
| `--save-activations` / `--no-save-activations` | Write `activations.npz` next to the results (default on) |
| `--load-activations PATH` | Re-run every analysis stage from a saved `activations.npz`, with no model and no GPU |
| `--n-selection-splits N` | Random pair partitions used to report how stable the split-sample layer choice is (default 200) |
| `--include-history` | Add multi-turn tool-use history |
| `--n-folds N` | Folds for cross-validation and cross-fitting (default 5) |
| `--n-repeats N` | Random partitions to average the probe CV over (default 1; use 10 for a reported run) |
| `--mlp-n-repeats N` | Separate repeat count for the MLP, which is far costlier per fit |
| `--n-bootstrap N` | Resamples for the DeltaP confidence interval (default 10,000) |
| `--n-label-permutations N` | Repeats of the shuffled-label control (default 10, 0 disables) |
| `--no-probe-cv` | Restore the old single 80/20 split, for comparison only |
| `--skip-robust` | Skip the cross-fitted / out-of-fold re-analysis |
| `--skip-heldout` | Skip the held-out evaluation of d_chat. Without it every AUROC in the main analysis is scored with a direction fitted on the same prompts (debugging only) |
