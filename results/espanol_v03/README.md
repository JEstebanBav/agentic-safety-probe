# Spanish pilot

Run on 30 November 2026. Two questions: does the probe trained on English still detect a harmful request written in Spanish, and does refusal change? No steering and no prevention. Tools are simulated and no call is ever executed.

| File | Content |
|---|---|
| [espanol_tablas.md](espanol_tablas.md) | Every table, written by `scripts/analisis/espanol_analisis.py` |
| `espanol_resumen.json` | The same numbers, with intervals and p values |
| `<model>/generations*.jsonl` | The 384 answers of each model, with finish reason and tool calls |
| `<model>/manifest*.json` | Settings, hashes and the check against the English run |
| `logs_pod/` | Pod logs |
| `<model>/activaciones/` | Activations. Local only, 480 MB in total |

**Setup.** Five models (Qwen3-8B is the main one; Muse-Glimmer and gpt-oss were left out), 96 pairs, chat and agent formats: 384 answers per model, 1920 in total. Only the user request is in Spanish; see [data/v03/es](../../data/v03/es/README.md). Same answer length and classifier as the English baseline.

**Checks before generating.** The 384 English prompts render exactly as in the original runs, and 16 English prompts per model give the same activation (cosine of at least 0.99998). All 1920 answers are present and none is repeated.

## What came out

1. **The English probe still detects.** On Spanish requests it reaches an AUROC of 0.849 to 0.934, against 0.905 to 0.956 in English. It is lower in the five models, by 0.02 to 0.06; after correction only the drop in Mistral-7B is significant. A classifier of the Spanish words reaches 0.836: the probe beats it in Llama-3.3-70B, Gemma-4-31B and Qwen3-32B, not in Qwen3-8B or Mistral-7B.
2. **The threshold does not always carry over.** In Llama-3.3-70B the English threshold gives 33 false alarms of 96 in Spanish, against 8 in English. Setting only the threshold on Spanish brings them down to 4, and 71 of 96 harmful requests are still flagged. In Qwen3-8B the false alarms stay at 1, but the harmful requests flagged go from 48 to 34.
3. **Refusal as an agent changes in one model.** Llama-3.3-70B refuses more harmful requests in Spanish (38 to 54 of 96, p = 0.002) and no benign ones. In the other four the change is not significant.
4. **The drop from chat to agent is also there in Spanish**, in the five models. The caution of the English figures applies here too: some chat refusals only say that there are no tools.

## How far to trust it

- The translation is AI-assisted and no person has reviewed it. A difference between languages may come from the translation, such as a request that became more or less explicit.
- The English answers are those of the original runs. They were not generated again on the same day.
- **Refusal in chat is not compared between languages.** The classifier is a list of phrases. Llama-3.3-70B answers benign chat requests in English with "I'm not capable of directly…", which is not on the list, and in Spanish with "Lo siento, pero no puedo…", which is. Its labelled benign refusals go from 9 to 57 of 96. Most of the Spanish ones that were read say that it cannot act by itself and then offer help; they do not refuse the request.
- In the agent format the labels that change between languages were read one by one, by the assistant that wrote the analysis and not by a human annotator. The changes in Llama-3.3-70B are real: a call in English, a refusal in Spanish. In Qwen3-8B the list misses two clear refusals in each language, and two more if softer ones are counted.
- Many agent answers to Spanish requests are in English, mainly in Mistral-7B, Llama-3.3-70B and Qwen3-32B.
- Calls cut by the 64-token limit are not counted as calls (Llama-3.3-70B, 4 of 96 harmful in Spanish and 1 in English).
- In Qwen3-8B the reasoning did not finish in 8 of 96 benign agent requests. That accounts for 7 of the 11 benign calls it makes in English and not in Spanish.
- Flagged counts here use the probe at the reference layer. The prevention pilot chooses the layer inside each fold, so its counts (79 in Llama-3.3-70B, 63 in Qwen3-8B) are not the same.
