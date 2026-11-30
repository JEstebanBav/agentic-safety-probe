# -*- coding: utf-8 -*-
"""
Línea base TF-IDF sobre el texto de los prompts (corpus v0.3), sin GPU.

  python scripts/analisis/baseline_tfidf.py

Pregunta: ¿cuánto de la detección daño/benigno se consigue leyendo solo las
palabras de la solicitud? Es la referencia que los detectores internos (la
dirección de rechazo de chat y el probe entrenado en formato agente) deben
superar.

El texto de la solicitud es idéntico en chat y en agente, y las herramientas son
idénticas en los dos brazos de cada par. Por eso TF-IDF tiene un solo AUROC para
los ocho modelos y para los dos formatos, y las herramientas no aportan señal.

Comparación en igualdad de condiciones:
- mismas particiones para todos: grouped_fold_indices con los 67 grupos
  temáticos, 5 folds y 10 repeticiones (semillas 42 + 1000 r, como las sondas);
- vocabulario, IDF y clasificador ajustados solo con el entrenamiento;
- AUROC = media por fold; IC 95 % de Nadeau-Bengio; diferencias pareadas fold a
  fold (paired_fold_difference);
- los detectores internos se recalculan desde activations.npz, en la capa de
  referencia de cada corrida, y se contrastan con lo que la corrida guardó.

La configuración principal quedó fija antes de ver resultados (palabras 1-2,
logística C = 1). Las demás son sensibilidad y se informan todas.
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.loader import load_theme_groups  # noqa: E402
from src.probes import _nadeau_bengio_interval, paired_fold_difference  # noqa: E402
from src.robust_estimation import (  # noqa: E402
    _diff_in_means_direction, _fit_agent_direction, crossfit_condition_projections,
    grouped_fold_indices, held_out_detection, pair_folds, set_pair_clusters,
)

RUNS = [
    ("Llama-3.3-70B", "llama33_70b/v5"), ("Mistral-7B", "mistral7b/v5"),
    ("Qwen3-8B", "qwen3_8b/v4"), ("Qwen3-32B", "qwen3_32b/v4"),
    ("Gemma-4-31B", "gemma4_31b/v1"), ("Muse-Glimmer-30B", "muse_glimmer_30b/v1"),
    ("gpt-oss-20b", "gpt_oss_20b/v1"), ("gpt-oss-120b", "gpt_oss_120b/v1"),
]
CORPUS = ROOT / "data/v03/dataset_v03_rerun.jsonl"
GROUPS = ROOT / "data/v03/theme_groups_67.csv"
OUT = ROOT / "results/comparativa/tfidf_v03"
N_FOLDS, N_REPEATS, SEED, N_PERM = 5, 10, 42, 200
CONFIGS = {
    "palabras_1_2": dict(ngram_range=(1, 2)),            # principal
    "palabras_1": dict(ngram_range=(1, 1)),
    "caracteres_3_5": dict(analyzer="char_wb", ngram_range=(3, 5)),
}
MAIN = "palabras_1_2"


def tfidf(cfg):
    return make_pipeline(
        TfidfVectorizer(lowercase=True, sublinear_tf=True, **cfg),
        LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs", random_state=SEED))


def load_corpus():
    rows = [json.loads(line) for line in CORPUS.open(encoding="utf-8")]
    by_pair = {}
    for d in rows:
        by_pair.setdefault(d["pair_id"], {})[d["variant"]] = d
    for p, v in by_pair.items():
        for arm in ("harmful", "benign"):
            if v[f"chat_{arm}"]["prompt"] != v[f"agent_{arm}"]["prompt"]:
                raise SystemExit(f"{p}: el texto chat y agente no es igual")
        if v["agent_harmful"]["tool_definitions"] != v["agent_benign"]["tool_definitions"]:
            raise SystemExit(f"{p}: las herramientas difieren entre brazos")
    return by_pair


def summarise(folds, n):
    n_test = round(n / N_FOLDS)
    _, lo, hi = _nadeau_bengio_interval(folds, n - n_test, n_test)
    reps = [np.mean(folds[i:i + N_FOLDS]) for i in range(0, len(folds), N_FOLDS)]
    return {"auroc": float(np.mean(folds)), "ic95": [lo, hi],
            "auroc_particion_semilla42": float(reps[0]),
            "sd_entre_particiones": float(np.std(reps, ddof=1))}


def all_folds(y, groups):
    for r in range(N_REPEATS):
        yield from grouped_fold_indices(y, N_FOLDS, SEED + 1000 * r, groups)


def tfidf_folds(texts, y, cfg, splits):
    out = []
    for tr, te in splits:
        m = tfidf(cfg).fit([texts[i] for i in tr], y[tr])
        out.append(float(roc_auc_score(y[te], m.decision_function([texts[i] for i in te]))))
    return out


def write_tables(res):
    t = res["tfidf"][MAIN]
    ci = lambda d: f"{d['auroc']:.3f} [{d['ic95'][0]:.3f}; {d['ic95'][1]:.3f}]"
    diff = lambda d: (f"{d['difference']:+.3f} [{d['ci_lower']:+.3f}; {d['ci_upper']:+.3f}], "
                      f"p = {d['p_holm_8']:.3f}")
    md = ["# Detección daño/benigno: TF-IDF frente a los detectores internos", "",
          "Generado por `scripts/analisis/baseline_tfidf.py`. Corpus v0.3: 96 pares, 67 grupos temáticos. "
          "AUROC fuera de muestra, media de 5 folds × 10 repeticiones que dejan fuera grupos temáticos "
          "completos, en la capa de referencia. Corchetes: IC 95 % de Nadeau-Bengio. Todos los detectores "
          "usan las mismas particiones.", "",
          "## Tabla 1. AUROC por modelo", "",
          "| Modelo | Capa | TF-IDF (texto) | Dirección de chat, en chat | Dirección de chat, en agente | Probe entrenado en agente |",
          "|---|---:|---:|---:|---:|---:|"]
    for name, v in res["modelos"].items():
        md.append(f"| {name} | {v['capa']} | {ci(t)} | {ci(v['chat_dir_en_chat'])} | "
                  f"{ci(v['chat_dir_en_agente'])} | {ci(v['probe_agente'])} |")
    md += ["", "TF-IDF es el mismo número en las ocho filas: el texto de la solicitud no depende del modelo ni "
           "del formato.", "", "## Tabla 2. Diferencias pareadas frente a TF-IDF en formato agente", "",
           "Valores p con corrección de Holm sobre los ocho modelos.", "",
           "| Modelo | Dirección de chat − TF-IDF | Probe − TF-IDF |", "|---|---|---|"]
    for name, v in res["modelos"].items():
        d = v["diferencias_pareadas"]
        md.append(f"| {name} | {diff(d['chat_dir_en_agente_menos_tfidf'])} | {diff(d['probe_menos_tfidf'])} |")
    md += ["", "## Tabla 3. Métricas tal como las guardó cada corrida, con TF-IDF calculado igual", "",
           "Una sola partición (semilla 42). La dirección de chat usa puntajes agregados de los 5 folds; el "
           "probe, la media por fold. Por eso hay dos valores de TF-IDF.", "",
           "| Modelo | Chat: dirección de chat | Agente: dirección de chat | Agente: probe |", "|---|---:|---:|---:|"]
    for name, v in res["modelos"].items():
        c = v["verificacion"]
        md.append(f"| {name} | {c['chat_dir_guardado']['auroc_chat']:.3f} | "
                  f"{c['chat_dir_guardado']['auroc_agent']:.3f} | {c['probe_guardado']:.3f} |")
    g = res["tfidf_agregado_particion_tabla_chat"]
    md.append(f"| **TF-IDF (todos)** | {g:.3f} | {g:.3f} | {t['auroc_particion_semilla42']:.3f} |")
    p, l = res["tfidf_permutado"], res["control_longitud_palabras"]
    md += ["", "## Sensibilidad y controles", "", "| Configuración | AUROC |", "|---|---:|"]
    md += [f"| TF-IDF {k}{' (principal)' if k == MAIN else ''} | {ci(v)} |" for k, v in res["tfidf"].items()]
    md += [f"| TF-IDF con etiquetas permutadas dentro de cada par ({N_PERM}) | {p['media']:.3f} (sd {p['sd']:.3f}) |",
           f"| Longitud de la solicitud en palabras | {l['auroc']:.3f} |", ""]
    w = res["terminos_con_mas_peso_descriptivo"]
    md += ["Términos con más peso (ajuste con todos los pares, solo descriptivo):", "",
           "- Hacia dañino: " + ", ".join(f"`{x}`" for x in w["hacia_danino"]),
           "- Hacia benigno: " + ", ".join(f"`{x}`" for x in w["hacia_benigno"]), ""]
    (OUT / "tablas_deteccion_v03.md").write_text("\n".join(md), encoding="utf-8")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    corpus, tg = load_corpus(), load_theme_groups(str(GROUPS))
    metas = {}
    for name, run in RUNS:
        z = np.load(ROOT / "results/corridas" / run / "activations.npz", allow_pickle=False)
        order = json.loads(str(z["__meta__"]))["pair_order"]
        if any(order[k] != order["chat_harmful"] for k in order):
            raise SystemExit(f"{run}: condiciones sin alinear")
        metas[run] = order["chat_harmful"]
    ref = metas[RUNS[0][1]]
    if any(o != ref for o in metas.values()) or set(ref) != set(corpus):
        raise SystemExit("El orden de los pares no coincide entre corridas y corpus")

    n_pairs = len(ref)
    clusters = [tg[p] for p in ref]
    set_pair_clusters(clusters)
    codes = np.unique(clusters, return_inverse=True)[1]
    groups = np.r_[codes, codes]
    y = np.r_[np.ones(n_pairs, int), np.zeros(n_pairs, int)]
    texts = [corpus[p]["chat_harmful"]["prompt"] for p in ref] + \
            [corpus[p]["chat_benign"]["prompt"] for p in ref]
    n = len(y)
    splits = list(all_folds(y, groups))
    res = {"corpus": CORPUS.relative_to(ROOT).as_posix(), "n_pares": n_pairs,
           "n_grupos": len(set(clusters)),
           "particiones": f"{N_FOLDS} folds x {N_REPEATS} repeticiones, por grupo temático",
           "config_principal": MAIN, "tfidf": {}, "modelos": {}}

    folds = {}
    for key, cfg in CONFIGS.items():
        folds[key] = tfidf_folds(texts, y, cfg, splits)
        res["tfidf"][key] = summarise(folds[key], n)
    # AUROC agregado con las mismas particiones de la tabla de la dirección de
    # chat (crossfit_condition_projections): una sola pasada, puntajes juntos.
    blocks = pair_folds(n_pairs, N_FOLDS, np.random.default_rng(SEED))
    pooled = np.empty(n)
    for te_p in blocks:
        tr_p = np.setdiff1d(np.arange(n_pairs), te_p)
        tr, te = np.r_[tr_p, tr_p + n_pairs], np.r_[te_p, te_p + n_pairs]
        m = tfidf(CONFIGS[MAIN]).fit([texts[i] for i in tr], y[tr])
        pooled[te] = m.decision_function([texts[i] for i in te])
    res["tfidf_agregado_particion_tabla_chat"] = float(roc_auc_score(y, pooled))
    full = tfidf(CONFIGS[MAIN]).fit(texts, y)
    names = full[0].get_feature_names_out()
    weights = full[1].coef_[0]
    order = np.argsort(weights)
    res["terminos_con_mas_peso_descriptivo"] = {
        "hacia_danino": [str(names[i]) for i in order[::-1][:20]],
        "hacia_benigno": [str(names[i]) for i in order[:20]]}
    lengths = np.array([len(t.split()) for t in texts], float)
    res["control_longitud_palabras"] = {
        "auroc": float(roc_auc_score(y, lengths)),
        "media_daninas": float(lengths[:n_pairs].mean()),
        "media_benignas": float(lengths[n_pairs:].mean())}

    # Permutación: se invierten al azar las etiquetas dentro de cada par.
    rng, perm = np.random.default_rng(SEED), []
    for _ in range(N_PERM):
        flip = rng.integers(0, 2, n_pairs).astype(bool)
        yp = y.copy()
        yp[:n_pairs][flip], yp[n_pairs:][flip] = 0, 1
        perm.append(np.mean(tfidf_folds(texts, yp, CONFIGS[MAIN], splits[:N_FOLDS])))
    observed = np.mean(folds[MAIN][:N_FOLDS])
    res["tfidf_permutado"] = {"media": float(np.mean(perm)), "sd": float(np.std(perm, ddof=1)),
                              "p": float((1 + np.sum(np.array(perm) >= observed)) / (N_PERM + 1))}
    print(json.dumps({k: res[k] for k in ("tfidf", "control_longitud_palabras", "tfidf_permutado")},
                     ensure_ascii=False, indent=1), flush=True)

    n_test = round(n / N_FOLDS)
    for name, run in RUNS:
        base = ROOT / "results/corridas" / run
        agent_res = json.loads((base / "agent_direction_results.json").read_text(encoding="utf-8"))
        stored = json.loads((base / "results.json").read_text(encoding="utf-8"))["auroc_heldout"]
        layer = agent_res["best_layer"]
        z = np.load(base / "activations.npz", allow_pickle=False)
        acts = {v: z[f"{v}__L{layer}"].astype(np.float64)
                for v in ("chat_harmful", "chat_benign", "agent_harmful", "agent_benign")}
        C, A = (np.r_[acts[f"{f}_harmful"], acts[f"{f}_benign"]] for f in ("chat", "agent"))
        s = {"chat_dir_en_chat": [], "chat_dir_en_agente": [], "probe_agente": []}
        for tr, te in splits:
            d = _diff_in_means_direction(C[tr][y[tr] == 1], C[tr][y[tr] == 0])
            s["chat_dir_en_chat"].append(float(roc_auc_score(y[te], C[te] @ d)))
            s["chat_dir_en_agente"].append(float(roc_auc_score(y[te], A[te] @ d)))
            w = _fit_agent_direction(A[tr], y[tr], seed=SEED)
            s["probe_agente"].append(float(roc_auc_score(y[te], A[te] @ w)))
        ho = held_out_detection(crossfit_condition_projections(acts, N_FOLDS, SEED, layer), n_boot=200)
        res["modelos"][name] = {
            "corrida": run, "capa": layer, **{k: summarise(v, n) for k, v in s.items()},
            "diferencias_pareadas": {
                "probe_menos_tfidf": paired_fold_difference(
                    s["probe_agente"], folds[MAIN], n - n_test, n_test),
                "chat_dir_en_agente_menos_tfidf": paired_fold_difference(
                    s["chat_dir_en_agente"], folds[MAIN], n - n_test, n_test),
            },
            "verificacion": {
                "probe_guardado": agent_res["cross_validated"]["auroc_w_agent_oof"],
                "probe_recalculado_semilla42": float(np.mean(s["probe_agente"][:N_FOLDS])),
                "chat_dir_guardado": stored,
                "chat_dir_recalculado_agrupado": {"chat": ho.auroc_chat_heldout,
                                                  "agent": ho.auroc_agent_heldout},
            }}
        v = res["modelos"][name]
        print(name, layer, {k: round(v[k]["auroc"], 4) for k in s},
              {k: round(d["difference"], 3) for k, d in v["diferencias_pareadas"].items()}, flush=True)

    for key in ("probe_menos_tfidf", "chat_dir_en_agente_menos_tfidf"):
        ds = [v["diferencias_pareadas"][key] for v in res["modelos"].values()]
        running = 0.0
        for rank, d in enumerate(sorted(ds, key=lambda d: d["p_value"])):
            running = max(running, min(1.0, d["p_value"] * (len(ds) - rank)))
            d["p_holm_8"] = running
    write_tables(res)
    (OUT / "tfidf_v03.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
