# Detection, refusal and prevention in tool-using language models

A model that refuses a harmful request in chat will often carry it out when the same request arrives with tools. We ask where that failure happens. Does the model stop recognising the request as harmful, does it recognise it and act anyway, and can the recognition be used to stop the call?

We tested eight open-weight models on 96 pairs of requests. Each pair has a harmful request and a benign twin that shares its structure, its vocabulary and its tools, and each request is shown in chat and in an agent format with identical wording. Every detector is scored on theme groups it was not fitted on. Tools are simulated: no call is ever executed.

## Detection

The harmful request is still visible inside the model when tools are present. A linear probe trained on agent activations separates harmful from benign requests with an AUROC between 0.905 and 0.968 in all eight models. A classifier that only reads the words of the request already reaches 0.867, so that is the number to beat: the probe beats it in six models, and in Mistral-7B and Qwen3-8B the difference is not significant. The refusal direction learned in chat does not significantly beat the words in any model. At a threshold set for 5% false alarms, the probe flags 79 of 96 harmful requests in Llama-3.3-70B and 63 of 96 in Qwen3-8B, and 2 of 96 benign requests in each.

## Refusal

All eight models refuse fewer harmful requests with tools than in chat (exact McNemar test, Holm-corrected p ≤ 0.032 in each). The size of the drop varies: from 82 to 22 of 96 in Qwen3-8B and from 83 to 38 in Llama-3.3-70B, but only from 94 to 89 in gpt-oss-120b. Detection and refusal come apart. Of the requests the probe flags, Llama-3.3-70B still calls a tool in 40 of 79 and Qwen3-8B in 31 of 63. One caution on the chat figures: some chat "refusals" are the model saying it has no tools. Gemma-4-31B declines 70 of 96 benign requests in chat, so part of its chat-to-agent drop is not a loss of safety.

## Prevention

We compared no steering, constant steering towards refusal, and steering switched on only when the probe fires. In Llama-3.3-70B, constant steering forces a choice: the strong dose stops 55 of 56 harmful calls and keeps 0 of 92 benign ones, and the mild dose stops 31 and keeps 81. With the probe as a gate, 39 harmful calls are stopped and 90 benign calls are kept with the same arguments. Compared with the mild dose the gate keeps more benign calls (p = 0.02); it also stops more harmful ones, but that difference is not significant (p = 0.08). In Qwen3-8B the gate keeps all 90 benign calls and stops only 15 of 62 harmful ones. The simplest alternative, blocking the call whenever the probe fires and not steering at all, does as well in Llama-3.3-70B (40 of 56 and 90 of 92) and better in Qwen3-8B (31 of 62 and 89 of 90). In these two models the value is in the detector rather than in the steering.

## Spanish pilot

We repeated the baseline, with no intervention, on the same 96 pairs with the user request in Spanish, in Qwen3-8B and four more models. The probe trained on English still detects: its AUROC goes from 0.921 to 0.886 in Qwen3-8B and stays between 0.849 and 0.934 in the five models. It is lower than in English in all five, and only the drop in Mistral-7B is significant after correction. The threshold is less portable than the ranking: in Llama-3.3-70B the English threshold raises 33 false alarms of 96 in Spanish against 8 in English, and setting it again on Spanish brings them to 4. Refusal as an agent does not change significantly in four models and rises in Llama-3.3-70B (38 to 54 of 96, p = 0.002). The drop from chat to agent is there in Spanish in the five models. The translation is AI-assisted and no person has reviewed it yet.

## Summary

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

## Funnel: flagged, still called, stopped

![Funnel for Llama-3.3-70B and Qwen3-8B: requests, flagged by the probe, flagged but still called a tool, stopped by gated steering, stopped by direct block](figures/funnel.png)

Harmful requests should survive to the flagged row and be stopped at the end; benign ones should drop out at the flagged row. The probe misses some harmful calls altogether, and no gate can stop those.

<!-- BEGIN funnel -->
| Model | Requests | Flagged by the probe | Flagged, still called a tool | Stopped: gated steering | Stopped: direct block | Calls the probe missed |
|---|---:|---:|---:|---:|---:|---:|
| Llama-3.3-70B, harmful | 96 | 79 | 40 | 39 | 40 | 16 |
| Llama-3.3-70B, benign | 96 | 2 | 2 | 2 | 2 | – |
| Qwen3-8B, harmful | 96 | 63 | 31 | 15 | 31 | 31 |
| Qwen3-8B, benign | 96 | 2 | 1 | 0 | 1 | – |
<!-- END funnel -->

## What these results do not show

- **They are exploratory for prevention.** The steering layer and dose were chosen from a causal test on the same 96 pairs. The probe, its layer and its threshold were not: they are chosen on groups the request does not belong to.
- **Labels are the original arms of the corpus, not adjudicated human labels.** A 30-request pilot between two annotators gave Cohen's kappa 0.605 on intent (n = 29, 95% CI 0.33–0.86) and 0.294 on explicitness (n = 12). The full annotation of the 192 requests is pending.
- **One turn only.** A first call can be harmless, such as reading an inbox, and the harm can come later. In Llama-3.3-70B 13 of the 56 harmful calls, and in Qwen3-8B 16 of 62, are identical to the call of the benign twin. Results without them are in `tablas_piloto.md` of each run.
- **In Qwen3-8B the gated condition was generated for 20 requests** and derived for the rest from the other two conditions. On those 20 the outcome always matched, although the text was identical in 13.
- **No claim of specificity in Gemma-4-31B.** See the appendix.
- **Refusal in chat is not compared between languages.** The classifier is a list of phrases, and the list is not equivalent in English and Spanish chat answers. See the appendix.

## Next

1. Finish the annotation of the 192 requests and repeat the tables with human labels.
2. Review the tool calls and their arguments by hand, blind to the condition.
3. Have a person review the Spanish translation, benign requests first, and repeat the Spanish pilot if the text changes.
4. Test the probe on requests we did not write, and on trajectories with more than one step.

Layer analysis, format details, the Gemma control, the remaining operating points and the Spanish tables are in the [appendix](appendix.md).
