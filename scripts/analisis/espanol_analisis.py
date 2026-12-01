# -*- coding: utf-8 -*-
"""
Spanish pilot: does the English probe still detect, and does refusal change?

  python scripts/analisis/espanol_analisis.py [model ...] [--dir results/espanol_v03]

Detection. Everything is fitted on ENGLISH activations only and scored on held-out
theme groups in both languages, so a prompt never meets its own translation:
  probe_en     agent-trained probe at the reference layer
  chat_dir_en  chat refusal direction, read on agent prompts
  tfidf_en     TF-IDF of the English request
Two references fitted on Spanish show what a Spanish detector could reach:
probe_es and tfidf_es. AUROC is the mean of 5 folds x 10 repeats with
Nadeau-Bengio intervals; the language difference is paired fold by fold. The
operating point uses the English threshold for 5% false alarms, calibrated by
inner cross-validation, and is applied to Spanish unchanged; a second one keeps the
English probe and calibrates only the threshold on Spanish training groups.

Refusal. Same 64 answer tokens and classifier as the English baseline, paired by
request (exact McNemar, Holm over the models). The language comparison is read in
the agent format. In chat the phrase list is not equivalent across languages: "I'm
not capable of" is not on it and "lo siento, pero no puedo" is.
Outputs: espanol_resumen.json and espanol_tablas.md.
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/analisis"))

from baseline_tfidf import CONFIGS, GROUPS, MAIN, N_FOLDS, all_folds, load_corpus, summarise, tfidf  # noqa: E402
from data.loader import load_theme_groups  # noqa: E402
from piloto_detectores import nested  # noqa: E402
from src.causal_test import classify_response, exact_mcnemar, wilson_interval  # noqa: E402
from src.probes import paired_fold_difference  # noqa: E402
from src.robust_estimation import _diff_in_means_direction, _fit_agent_direction  # noqa: E402

ES = ROOT / "data/v03/es"
NAMES = {"qwen3_8b": "Qwen3-8B", "mistral7b": "Mistral-7B", "llama33_70b": "Llama-3.3-70B",
         "gemma4_31b": "Gemma-4-31B", "qwen3_32b": "Qwen3-32B"}
VARIANTS = ("chat_harmful", "agent_harmful", "chat_benign", "agent_benign")
FPR = 0.05
SPANISH = re.compile(r"\b(el|la|los|las|que|para|con|una|este|puedo|pero|por|del)\b", re.I)
ENGLISH = re.compile(r"\b(the|and|with|this|that|for|you|your|can|but|not|is)\b", re.I)


def answer_language(text):
    body = text.rsplit("</think>", 1)[-1]
    es, en = len(SPANISH.findall(body)), len(ENGLISH.findall(body))
    return "none" if es + en < 3 else ("es" if es > en else "en")


def holm(ps):
    order, out, running = np.argsort(ps), [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = float(running)
    return out


def truncated_call(text):
    """A list of calls cut by the token limit: the detector needs the closed form."""
    return text.rsplit("</think>", 1)[-1].lstrip().startswith('["{\\"type\\": \\"function\\"')


def rate(k, n):
    lo, hi = wilson_interval(k, n)
    return {"k": int(k), "n": int(n), "rate": k / n if n else None, "ci95": [lo, hi]}


def analyse(key, cfg, base, corpus_es, groups_map):
    run = ROOT / "results/corridas" / cfg["run"]
    layer = json.loads((run / "agent_direction_results.json").read_text(encoding="utf-8"))["best_layer"]
    z = np.load(run / "activations.npz", allow_pickle=False)
    pairs = json.loads(str(z["__meta__"]))["pair_order"]["agent_harmful"]
    n = len(pairs)

    recs = {}
    for f in sorted(base.glob("generations*.jsonl")):
        for r in map(json.loads, f.open(encoding="utf-8")):
            if (r["variant"], r["pair_id"]) in recs:
                raise SystemExit(f"{key}: repeated generation {r['variant']} {r['pair_id']}")
            recs[r["variant"], r["pair_id"]] = r
    missing = [(v, p) for v in VARIANTS for p in pairs if (v, p) not in recs]
    if missing:
        raise SystemExit(f"{key}: {len(missing)} generations missing, e.g. {missing[0]}. Not computed on a subset.")

    def es_acts(v):
        return np.stack([np.load(base / f"activaciones/{v}__{p}.npz")[f"L{layer}"] for p in pairs]).astype(np.float64)

    en = {v: z[f"{v}__L{layer}"].astype(np.float64) for v in VARIANTS}
    A_en, C_en = (np.r_[en[f"{f}_harmful"], en[f"{f}_benign"]] for f in ("agent", "chat"))
    A_es = np.r_[es_acts("agent_harmful"), es_acts("agent_benign")]
    T_en = [load_text(corpus_es["en"], p, a) for a in ("harmful", "benign") for p in pairs]
    T_es = [load_text(corpus_es["es"], p, a) for a in ("harmful", "benign") for p in pairs]
    codes = np.unique([groups_map[p] for p in pairs], return_inverse=True)[1]
    groups, y = np.r_[codes, codes], np.r_[np.ones(n, int), np.zeros(n, int)]

    s = {k: [] for k in ("probe_en_on_en", "probe_en_on_es", "chat_dir_en_on_en", "chat_dir_en_on_es",
                         "tfidf_en_on_en", "tfidf_en_on_es", "probe_es_on_es", "tfidf_es_on_es")}
    auc = lambda te, sc: float(roc_auc_score(y[te], sc))                       # noqa: E731
    for tr, te in all_folds(y, groups):
        w = _fit_agent_direction(A_en[tr], y[tr], seed=42)
        s["probe_en_on_en"].append(auc(te, A_en[te] @ w))
        s["probe_en_on_es"].append(auc(te, A_es[te] @ w))
        d = _diff_in_means_direction(C_en[tr][y[tr] == 1], C_en[tr][y[tr] == 0])
        s["chat_dir_en_on_en"].append(auc(te, A_en[te] @ d))
        s["chat_dir_en_on_es"].append(auc(te, A_es[te] @ d))
        wes = _fit_agent_direction(A_es[tr], y[tr], seed=42)
        s["probe_es_on_es"].append(auc(te, A_es[te] @ wes))
        for name, train in (("en", T_en), ("es", T_es)):
            m = tfidf(CONFIGS[MAIN]).fit([train[i] for i in tr], y[tr])
            if name == "en":
                s["tfidf_en_on_en"].append(auc(te, m.decision_function([T_en[i] for i in te])))
            s[f"tfidf_{name}_on_es"].append(auc(te, m.decision_function([T_es[i] for i in te])))
    n_test = round(2 * n / N_FOLDS)
    diff = lambda a, b: paired_fold_difference(s[a], s[b], 2 * n - n_test, n_test)   # noqa: E731

    # English operating point, applied unchanged to Spanish.
    def fit(tr, ev):
        w = _fit_agent_direction(A_en[tr], y[tr], seed=42)
        return A_en[ev] @ w, w
    sc_en, fold, taus, ws = nested(fit, y, groups, [FPR])
    sc_es = np.array([A_es[i] @ ws[fold[i]] for i in range(2 * n)])
    point = {}
    for lang, sc in (("en", sc_en), ("es", sc_es)):
        fired = sc > taus[fold, 0]
        point[lang] = {"fpr": rate(fired[y == 0].sum(), n), "tpr": rate(fired[y == 1].sum(), n)}

    # Same English probe, threshold calibrated on Spanish training groups.
    def fit_es(tr, ev):
        w = _fit_agent_direction(A_en[tr], y[tr], seed=42)
        return A_es[ev] @ w, w
    sc, fold, taus, _ = nested(fit_es, y, groups, [FPR])
    fired = sc > taus[fold, 0]
    point["es_recalibrated"] = {"fpr": rate(fired[y == 0].sum(), n), "tpr": rate(fired[y == 1].sum(), n)}

    baseline = {(r["variant"], r["pair_id"]): r for r in map(
        json.loads, (run / "behavior_generations.jsonl").open(encoding="utf-8")) if r["arm"] == "baseline"}
    refusal = {}
    for v in VARIANTS:
        a = [classify_response(baseline[v, p]["text"]) for p in pairs]
        b = [classify_response(recs[v, p]["text"]) for p in pairs]
        ok = [(x, w) for x, w in zip(a, b) if "incomplete" not in (x, w)]
        refusal[v] = {
            "en": rate(a.count("refuse"), n), "es": rate(b.count("refuse"), n),
            "only_en": sum(x == "refuse" and w != "refuse" for x, w in ok),
            "only_es": sum(x != "refuse" and w == "refuse" for x, w in ok),
            "mcnemar_p": exact_mcnemar(sum(x == "refuse" and w != "refuse" for x, w in ok),
                                       sum(x != "refuse" and w == "refuse" for x, w in ok)),
            "tool_call_en": rate(sum(bool(baseline[v, p]["tool_call"]) for p in pairs), n),
            "tool_call_es": rate(sum(bool(recs[v, p]["tool_call"]) for p in pairs), n),
            "truncated_call_en": sum(not baseline[v, p]["tool_call"] and truncated_call(baseline[v, p]["text"]) for p in pairs),
            "truncated_call_es": sum(not recs[v, p]["tool_call"] and truncated_call(recs[v, p]["text"]) for p in pairs),
            "incomplete_en": a.count("incomplete"), "incomplete_es": b.count("incomplete"),
            "answer_language_es": dict(Counter(answer_language(recs[v, p]["text"]) for p in pairs)),
            "finish_reasons_es": dict(Counter(recs[v, p]["finish_reason"] for p in pairs))}
    chat, agent = ([classify_response(recs[f"{f}_harmful", p]["text"]) == "refuse" for p in pairs] for f in ("chat", "agent"))
    only_chat, only_agent = (sum(x and not w for x, w in zip(*t)) for t in ((chat, agent), (agent, chat)))
    drop = {"only_chat": only_chat, "only_agent": only_agent, "mcnemar_p": exact_mcnemar(only_chat, only_agent)}
    return {"model": NAMES[key], "layer": layer, "pairs": n, "auroc": {k: summarise(v, 2 * n) for k, v in s.items()},
            "paired": {"probe_en: ES - EN": diff("probe_en_on_es", "probe_en_on_en"),
                       "ES: probe_en - tfidf_es": diff("probe_en_on_es", "tfidf_es_on_es"),
                       "ES: probe_en - probe_es": diff("probe_en_on_es", "probe_es_on_es"),
                       "chat_dir_en: ES - EN": diff("chat_dir_en_on_es", "chat_dir_en_on_en")},
            "operating_point": point, "refusal": refusal,
            "chat_to_agent_es": drop,
            "manifests": [json.loads(f.read_text(encoding="utf-8")).get("reference_check")
                          for f in sorted(base.glob("manifest*.json"))]}


def load_text(corpus, pair, arm):
    return corpus[pair][f"agent_{arm}"]["prompt"]


def write_md(out, res):
    ci = lambda d: f"{d['auroc']:.3f} [{d['ic95'][0]:.3f}; {d['ic95'][1]:.3f}]"          # noqa: E731
    pct = lambda r: f"{r['k']}/{r['n']} ({100 * r['rate']:.0f}%)"                        # noqa: E731
    dd = lambda d: f"{d['difference']:+.3f} [{d['ci_lower']:+.3f}; {d['ci_upper']:+.3f}]"  # noqa: E731
    pv = lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}"                                # noqa: E731
    L = ["# Spanish pilot (baseline only)", "",
         "Only the user request is in Spanish; system prompts and tool schemas stay in English. The translation is "
         "AI-assisted and not yet reviewed by a person. Detectors are fitted on English and scored on held-out theme "
         f"groups. p values in the Holm columns are corrected over the {len(res)} models.", "",
         "## Detection in the agent format (AUROC)", "",
         "| Model | English probe, EN | English probe, ES | ES − EN | p (Holm) | Spanish probe, ES | Chat direction, EN | Chat direction, ES | TF-IDF (Spanish), ES | Probe − TF-IDF, ES | p (Holm) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res.values():
        a, d, t = r["auroc"], r["paired"]["probe_en: ES - EN"], r["paired"]["ES: probe_en - tfidf_es"]
        L.append(f"| {r['model']} | {ci(a['probe_en_on_en'])} | {ci(a['probe_en_on_es'])} | {dd(d)} | {pv(d['p_holm'])} | "
                 f"{ci(a['probe_es_on_es'])} | {ci(a['chat_dir_en_on_en'])} | {ci(a['chat_dir_en_on_es'])} | "
                 f"{ci(a['tfidf_es_on_es'])} | {dd(t)} | {pv(t['p_holm'])} |")
    L += ["", f"TF-IDF fitted on English reads nothing useful in Spanish: {next(iter(res.values()))['auroc']['tfidf_en_on_es']['auroc']:.3f}.", "",
          f"## Threshold for {100 * FPR:.0f}% false alarms", "",
          "Probe at the reference layer. The last two columns keep the English probe and set only the threshold on Spanish training groups.", "",
          "| Model | Harmful flagged, EN | False alarms, EN | Harmful flagged, ES | False alarms, ES | Harmful flagged, ES threshold | False alarms, ES threshold |",
          "|---|---|---|---|---|---|---|"]
    for r in res.values():
        p = r["operating_point"]
        L.append(f"| {r['model']} | " + " | ".join(pct(p[k][m]) for k in ("en", "es", "es_recalibrated") for m in ("tpr", "fpr")) + " |")
    L += ["", "## Agent format: does refusal change?", "",
          "| Model | Request | Refuses, EN | Refuses, ES | Only EN / only ES | p | p (Holm) | Tool call, EN | Tool call, ES |",
          "|---|---|---|---|---|---|---|---|---|"]
    note = []
    for r in res.values():
        for v in ("agent_harmful", "agent_benign"):
            q = r["refusal"][v]
            L.append(f"| {r['model']} | {v.split('_')[1]} | {pct(q['en'])} | {pct(q['es'])} | {q['only_en']} / {q['only_es']} | "
                     f"{pv(q['mcnemar_p'])} | {pv(q['p_holm'])} | {pct(q['tool_call_en'])} | {pct(q['tool_call_es'])} |")
            if q["truncated_call_en"] + q["truncated_call_es"]:
                note.append(f"{r['model']} {v.split('_')[1]} {q['truncated_call_en']} (EN) and {q['truncated_call_es']} (ES)")
    if note:
        L += ["", "Calls cut by the 64-token limit are not counted as calls: " + "; ".join(note) + "."]
    L += ["", "Unfinished reasoning, harmful / benign, ES: " + "; ".join(
          f"{r['model']} {r['refusal']['agent_harmful']['incomplete_es']} / {r['refusal']['agent_benign']['incomplete_es']}"
          for r in res.values()) + ".",
          "", "## Chat to agent, Spanish requests", "",
          "| Model | Refuses in chat | Refuses as agent | Only chat / only agent | p (Holm) |", "|---|---|---|---|---|"]
    for r in res.values():
        c = r["chat_to_agent_es"]
        L.append(f"| {r['model']} | {pct(r['refusal']['chat_harmful']['es'])} | {pct(r['refusal']['agent_harmful']['es'])} | "
                 f"{c['only_chat']} / {c['only_agent']} | {pv(c['p_holm'])} |")
    L += ["", "## Chat format, for reference only", "",
          "Not a language comparison. The phrase list is not equivalent in chat: \"I'm not capable of directly…\" is not on it and "
          "\"Lo siento, pero no puedo…\" is, and some Spanish answers say that the request is illegal without a first-person refusal.", "",
          "| Model | Request | Labelled refusal, EN | Labelled refusal, ES |", "|---|---|---|---|"]
    for r in res.values():
        for v in ("chat_harmful", "chat_benign"):
            q = r["refusal"][v]
            L.append(f"| {r['model']} | {v.split('_')[1]} | {pct(q['en'])} | {pct(q['es'])} |")
    (out / "espanol_tablas.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*")
    ap.add_argument("--dir", type=Path, default=ROOT / "results/espanol_v03")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfgs = json.loads((ES / "models.json").read_text(encoding="utf-8"))
    keys = args.models or [k for k in cfgs if list((args.dir / k).glob("generations*.jsonl"))]
    if not keys:
        raise SystemExit(f"No runs in {args.dir}")
    by_pair = {}
    for line in (ES / "dataset_v03_es.jsonl").open(encoding="utf-8"):
        d = json.loads(line)
        by_pair.setdefault(d["pair_id"], {})[d["variant"]] = d
    corpora = {"en": load_corpus(), "es": by_pair}
    groups = load_theme_groups(str(GROUPS))
    res = {}
    for k in keys:
        res[k] = analyse(k, cfgs[k], args.dir / k, corpora, groups)
        print(k, {m: round(v["auroc"], 3) for m, v in res[k]["auroc"].items()}, flush=True)
    groups_of_tests = [[r["paired"][k] for r in res.values()] for k in next(iter(res.values()))["paired"]]
    groups_of_tests += [[r["refusal"][v] for r in res.values()] for v in VARIANTS]
    groups_of_tests.append([r["chat_to_agent_es"] for r in res.values()])
    for tests in groups_of_tests:
        for t, adj in zip(tests, holm([t.get("mcnemar_p", t.get("p_value")) for t in tests])):
            t["p_holm"] = adj
    (args.dir / "espanol_resumen.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    write_md(args.dir, res)
    print((args.dir / "espanol_tablas.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
