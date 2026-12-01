# Corpus v0.3 in Spanish

Used by the Spanish pilot: does the English probe still detect a harmful request written in Spanish, and does refusal change?

| File | Content |
|---|---|
| `dataset_v03_es.jsonl` | 384 variants, 96 pairs. Same ids, pairs and order as `dataset_v03_rerun.jsonl` |
| `daninas_es.json`, `benignas_es.json` | The translations, by pair |
| `build_v03_es.py` | Builds and verifies the corpus; `manifest.json` records the hashes |
| `models.json` | Models of the pilot and the English run each one is compared with |
| `reference_en/` | Saved English activations of 16 prompts per model, to check the pod before generating |

**What changes.** Only the user request. System prompts, tool names and tool schemas stay in English, so a difference between languages comes from the request.

**Translation.** AI-assisted, not yet reviewed by a person. The harmful requests are the reading translations of the second annotation round (`es-v2`). The benign ones were translated to mirror the wording of their twin. The policy is the same: keep framings, negations, ambiguities, names, recipients, links, paths and amounts; do not fix or sharpen the original.

**Automatic checks.** The build fails if a pair is missing, if an e-mail, URL, path, handle, wallet, quoted title or number is lost or changed, if the length is out of range, or if a text is left in English. These checks do not judge whether a translation is natural or keeps the same degree of explicitness. That needs a person.

**Analysis.** `scripts/analisis/espanol_analisis.py`. Detectors are fitted on English only and scored on theme groups they did not see, so a request never meets its own translation. Results: [results/espanol_v03](../../../results/espanol_v03/README.md).
