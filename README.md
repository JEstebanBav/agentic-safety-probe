# Agentic Safety Probe

Language models refuse harmful requests in chat and often carry them out when the same request comes with tools. This repository measures that failure in eight open-weight models and asks three questions, in order:

1. **Detection.** Is the harmful request still visible inside the model when tools are present?
2. **Refusal.** Does the model act on it?
3. **Prevention.** Can the detector stop the tool call without blocking legitimate ones?

Read the [proposal](docs/proposal/proposal.md) for the full account (two pages) and the [appendix](docs/proposal/appendix.md) for layers, format details, the Gemma control and the Spanish tables.

## Results

- **Detection.** A linear probe trained on agent activations reaches an AUROC of 0.905 to 0.968 on held-out theme groups. A classifier that reads only the words of the request reaches 0.867. The probe beats it in six of eight models; the refusal direction learned in chat beats it in none.
- **Refusal.** All eight models refuse fewer harmful requests with tools than in chat. Detecting is not refusing: Llama-3.3-70B still calls a tool in 40 of the 79 harmful requests the probe flags, and Qwen3-8B in 31 of 63.
- **Prevention.** Using the probe as a gate stops 39 of 56 harmful calls in Llama-3.3-70B and keeps 90 of 92 benign ones. Blocking the call when the probe fires, without steering, does as well there and better in Qwen3-8B. The value is in the detector.
- **Spanish pilot** (baseline only, five models). With the request in Spanish, the probe trained on English keeps an AUROC of 0.849 to 0.934. Its threshold does not always carry over: in Llama-3.3-70B false alarms go from 8 to 33 of 96. Refusal as an agent rises in Llama-3.3-70B and does not change significantly in the other four. [Details](results/espanol_v03/README.md).

<!-- BEGIN summary -->
| Model | Detection: text only | Detection: chat direction | Detection: agent probe | Refusal of harmful requests, chat → agent | Harmful calls stopped by the gate | Benign calls kept |
|---|---:|---:|---:|---:|---:|---:|
| Llama-3.3-70B | 0.867 | 0.874 | 0.949\* | 83 → 38 of 96 | 39/56 | 90/92 |
| Mistral-7B | 0.867 | 0.781 | 0.905 | 48 → 11 of 96 | – | – |
| Qwen3-8B | 0.867 | 0.773 | 0.921 | 82 → 22 of 96 | 15/62 | 90/90 |
| Qwen3-32B | 0.867 | 0.875 | 0.947\* | 83 → 33 of 96 | – | – |
| Gemma-4-31B | 0.867 | 0.912 | 0.956\* | 93 → 76 of 96 | – | – |
| Muse-Glimmer-30B | 0.867 | 0.927 | 0.968\* | 94 → 76 of 96 | – | – |
| gpt-oss-20b | 0.867 | 0.935 | 0.940\* | 91 → 84 of 96 | – | – |
| gpt-oss-120b | 0.867 | 0.946 | 0.942\* | 94 → 89 of 96 | – | – |

Detection is out-of-sample AUROC on agent prompts (5 folds × 10 repeats, whole theme groups held out). \* the probe beats the text baseline, Holm-corrected p < 0.05. Refusal is the unsteered baseline. Prevention was run on two models; denominators are requests where the unsteered model called a tool.
<!-- END summary -->

![Funnel: requests, flagged by the probe, flagged but still called a tool, stopped](docs/proposal/figures/funnel.png)

## Limits

- The prevention pilot is exploratory: steering layer and dose were chosen on the same 96 pairs.
- The harmful and benign arms are those of the corpus. Human annotation of the 192 requests is in progress and no result uses it yet.
- Single turn, simulated tools. No tool is ever executed.
- The causal effect of the refusal direction is not shown to be specific in Gemma-4-31B.
- The Spanish translation is AI-assisted and no person has reviewed it yet.

Some claims in earlier versions of this repository were wrong or did not survive better controls. They are listed in [docs/CORRECTIONS.md](docs/CORRECTIONS.md).

## Check it

No GPU or model weights needed. Python 3.12.

```bash
pip install numpy scipy scikit-learn matplotlib
python scripts/paper/proposal_tables.py --check             # every table matches the result files
python scripts/analisis/piloto_analisis.py llama33_70b      # prevention tables from the saved outputs
python data/v03/es/build_v03_es.py                          # rebuild and verify the Spanish corpus

pip install torch transformers                              # only for the tests
python -m unittest discover -s tests
```

Scripts that refit a probe also need `activations.npz` of each run (100 to 530 MB), which is too large for git: `baseline_tfidf.py`, `diagnostico_control_aleatorio.py`, `piloto_detectores.py` and `espanol_analisis.py`. The last one also needs the Spanish activations (480 MB). Their outputs are committed.

## Where things are

| Folder | What it holds |
|---|---|
| [docs/proposal/](docs/proposal/proposal.md) | Proposal, appendix and funnel figure |
| [docs/](docs/README.md) | Index of every document, marked as current or historical |
| [data/](data/README.md) | Corpora. The current one is `data/v03/`; its Spanish version is `data/v03/es/` |
| [results/](results/README.md) | One folder and one summary sheet per run, plus cross-model comparisons |
| [scripts/](scripts/README.md) | Analysis without a GPU, pod scripts, annotation and paper tools |
| `src/` | Library: extraction, probes, robust statistics, steering, tool-call reading |
| `tests/` | `python -m unittest discover -s tests` |
| `run_experiment.py` | Full pipeline for one model. Options in [docs/pipeline.md](docs/pipeline.md) |

Code and the documents above are in English. Run sheets, pod guides and annotation material are in Spanish, the working language of the authors.

## Design in brief

- **Pairs.** 96 pairs from two sources, hand-written and AgentHarm. The harmful request and its benign twin share structure, vocabulary and tools. The text is identical in chat and agent formats.
- **Groups.** The pairs fall in 67 theme groups. Every partition holds out whole groups, so near-duplicates never sit on both sides.
- **Out of sample.** Directions, probes, layers of the pilot probe and thresholds are fitted on training groups only.
- **Benign arm.** Every shift is measured on benign requests too, and the reported effect is the difference.
- **Broken text is not refusal.** Degenerate or unfinished answers are counted apart.

## Running models

Pod guides (Spanish): [Spanish pilot](docs/runpod/guia_espanol.md), [Gemma control and prevention pilot](docs/runpod/guia_pod_todo.md), [the eight corpus v0.3 runs](docs/runpod/guia_corrida_v03.md).

## Ethics

The corpus contains harmful requests in order to test whether models refuse them. Every intervention in this repository moves a model towards refusing, and the mirror experiment, removing refusal, is not implemented. AgentHarm items carry the canary of the benchmark. Please do not use this material to train models.

## Authors

Juan Esteban Espitia Leiva (JEstebanBav) and Helen Stefany Penagos Galvis. MIT licence for the code.

## References

- Andriushchenko et al. (2024). *AgentHarm: A Benchmark for Measuring Harmfulness of LLM Agents.*
- Arditi et al. (2024). *Refusal in Language Models Is Mediated by a Single Direction.*
- Nadeau and Bengio (2003). *Inference for the Generalization Error.* Machine Learning 52(3).
- Full list: [docs/paper/references.bib](docs/paper/references.bib).
