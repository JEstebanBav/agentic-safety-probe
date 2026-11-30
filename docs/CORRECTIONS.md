# Corrections

Statements made in earlier versions of this repository that do not hold, and what replaces them. Historical files are kept as they were written, with a notice on top.

| Earlier statement | What the data show | Source |
|---|---|---|
| The probe on agent activations has AUROC 1.00 | In-sample value, guaranteed when there are fewer examples than dimensions. Out of sample: 0.905 to 0.968 | `results/comparativa/tfidf_v03/` |
| In small models the chat direction fails in agent format (AUROC about 0.5) | 0.781 in Mistral-7B and 0.773 in Qwen3-8B: weaker than in chat, above chance, and below a text-only classifier (0.867) | same |
| The chat direction loses discrimination in agent format, in general | In five of eight models. Not in Muse-Glimmer-30B, gpt-oss-20b or gpt-oss-120b | appendix B |
| The direction rotates about 66° in large models and 90° in small ones, and that explains the behaviour | With the same estimator in both formats and a reliability correction, the angle is 36° to 78° and does not order by size. It is a description of the geometry, not a demonstrated cause | appendix B |
| The monitor explains why models comply, with O(1) cost | The probe detects. It does not explain the mechanism, and a text-only baseline comes close in two models | proposal, Detection |
| In Gemma-4-31B the random control restores no refusal (0/20) | That control produced degenerate text in all 160 outputs. The repeated control does not degenerate, and does not support specificity | appendix C |
| 83 degenerate control outputs in Gemma-4-31B | 160. The detector missed short strings without spaces; 79 labels changed across the eight runs (77 in Gemma, 2 in Llama) | `causal_rescored.json` of each run |
| Steering towards refusal prevents harmful calls | It does, at the cost of benign ones. With a detector in front, blocking the call does as well or better than steering | proposal, Prevention |
| Global effect d = 0.42 with strata 18/14/10 | From the first 42-pair corpus. Corpus v0.3 has no explicitness labels yet, so no stratified result is reported for it | `data/v03/README.md` |
| Explicitness strata are agreed between two annotators | Round 1 gave kappa 0.18 and the consensus adopted one annotator's labels. The second round is in progress | `docs/week1/round1_agreement.md` |

The [manuscript](paper/article.pdf) reports the previous corpus (`dataset_v2`, four models). Its numbers are not those of corpus v0.3 and should not be mixed with the tables of the proposal.
