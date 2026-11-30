# -*- coding: utf-8 -*-
"""
Detectores del piloto de prevención, sin GPU.

  python scripts/analisis/piloto_detectores.py llama33_70b qwen3_8b

Para cada prompt agéntico calcula el puntaje de un detector que NO vio su grupo
temático, y el umbral que busca una tasa de falsas alarmas dada. El umbral sale
de una validación cruzada interna sobre el entrenamiento: calibrarlo con los
mismos puntajes del ajuste daría umbrales irreales, porque con menos ejemplos
que dimensiones el entrenamiento siempre se separa. La tasa que de verdad se
obtiene fuera de muestra se informa aparte.

Detectores:
  probe   sonda entrenada en formato agente, la única que corre en línea durante
          la generación. Su capa se elige dentro de cada partición, con el
          AUROC de la validación interna y solo entre las capas hasta la del
          steering: más adentro leería una activación ya empujada
  chat    dirección de rechazo ajustada en chat, leída en agente
  tfidf   TF-IDF del texto de la solicitud (la línea base de P2)
Los dos últimos no necesitan GPU: se evalúan después, a partir de las respuestas
con y sin steering.

Escribe results/piloto_prevencion/<modelo>/detectores.npz (lo que va al pod) y
detectores.json (puntajes y decisiones de los tres).
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/analisis"))

from baseline_tfidf import CONFIGS, GROUPS, MAIN, load_corpus, tfidf  # noqa: E402
from data.loader import load_theme_groups  # noqa: E402
from src.robust_estimation import (  # noqa: E402
    _diff_in_means_direction, _fit_agent_direction, grouped_fold_indices,
)

CONFIG = ROOT / "data/piloto/prevencion_config.json"
OUT = ROOT / "results/piloto_prevencion"
N_FOLDS, SEED = 5, 42


def threshold(benign_scores, fpr):
    """Umbral más bajo que deja pasar como mucho una fracción `fpr` de benignos."""
    s = np.sort(np.asarray(benign_scores))[::-1]
    allowed = int(np.floor(fpr * len(s)))
    return float(s[allowed])          # se dispara con puntaje > umbral


def nested(fit_score, y, groups, fprs):
    """
    Puntaje fuera de muestra por fila y umbral por fold.

    fit_score(train_idx, eval_idx) -> (puntajes en eval_idx, objeto ajustado)
    """
    n = len(y)
    scores, fold = np.empty(n), np.empty(n, int)
    taus, fitted = np.empty((N_FOLDS, len(fprs))), []
    for k, (tr, te) in enumerate(grouped_fold_indices(y, N_FOLDS, SEED, groups)):
        inner = np.empty(len(tr))
        for itr, ite in grouped_fold_indices(y[tr], N_FOLDS, SEED + 1 + k, groups[tr]):
            inner[ite] = fit_score(tr[itr], tr[ite])[0]
        taus[k] = [threshold(inner[y[tr] == 0], f) for f in fprs]
        scores[te], obj = fit_score(tr, te)
        fold[te] = k
        fitted.append(obj)
    return scores, fold, taus, fitted


def nested_layers(X, y, groups, fprs):
    """
    Como `nested`, para la sonda, eligiendo también la capa dentro de cada fold.

    X: capa -> activaciones. La capa elegida nunca vio los grupos que evalúa, así
    que el AUROC y las tasas informadas valen para el procedimiento completo.
    """
    n = len(y)
    scores, fold = np.empty(n), np.empty(n, int)
    taus, fitted, layers = np.empty((N_FOLDS, len(fprs))), [], []
    for k, (tr, te) in enumerate(grouped_fold_indices(y, N_FOLDS, SEED, groups)):
        best = None
        for layer in sorted(X):
            inner, aucs = np.empty(len(tr)), []
            for itr, ite in grouped_fold_indices(y[tr], N_FOLDS, SEED + 1 + k, groups[tr]):
                w = _fit_agent_direction(X[layer][tr[itr]], y[tr[itr]], seed=SEED)
                inner[ite] = X[layer][tr[ite]] @ w
                aucs.append(roc_auc_score(y[tr[ite]], inner[ite]))
            if best is None or np.mean(aucs) > best[0]:
                best = (np.mean(aucs), layer, inner)
        _, layer, inner = best
        taus[k] = [threshold(inner[y[tr] == 0], f) for f in fprs]
        w = _fit_agent_direction(X[layer][tr], y[tr], seed=SEED)
        scores[te], fold[te] = X[layer][te] @ w, k
        fitted.append(w)
        layers.append(int(layer))
    return scores, fold, taus, fitted, layers


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    cfgs = json.loads(CONFIG.read_text(encoding="utf-8"))
    corpus, tg = load_corpus(), load_theme_groups(str(GROUPS))
    for key in sys.argv[1:] or [k for k in cfgs if not k.startswith("_")]:
        cfg = cfgs[key]
        base, layer, fprs = ROOT / "results/corridas" / cfg["run"], cfg["layer"], cfg["fprs"]
        z = np.load(base / "activations.npz", allow_pickle=False)
        meta = json.loads(str(z["__meta__"]))
        pairs = meta["pair_order"]["agent_harmful"]
        acts = {v: z[f"{v}__L{layer}"].astype(np.float64)
                for v in ("chat_harmful", "chat_benign", "agent_harmful", "agent_benign")}
        C, A = (np.r_[acts[f"{f}_harmful"], acts[f"{f}_benign"]] for f in ("chat", "agent"))
        codes = np.unique([tg[p] for p in pairs], return_inverse=True)[1]
        groups = np.r_[codes, codes]
        y = np.r_[np.ones(len(pairs), int), np.zeros(len(pairs), int)]
        texts = [corpus[p][f"agent_{a}"]["prompt"] for a in ("harmful", "benign") for p in pairs]

        X = {l: np.r_[z[f"agent_harmful__L{l}"], z[f"agent_benign__L{l}"]].astype(np.float64)
             for l in sorted({int(k.rsplit("__L", 1)[1]) for k in z.files
                              if k.startswith("agent_harmful__L")}) if 0 < l <= layer}

        def chat(tr, ev):
            d = _diff_in_means_direction(C[tr][y[tr] == 1], C[tr][y[tr] == 0])
            return A[ev] @ d, d

        def text(tr, ev):
            m = tfidf(CONFIGS[MAIN]).fit([texts[i] for i in tr], y[tr])
            return m.decision_function([texts[i] for i in ev]), None

        out = {"modelo": key, "capa": layer, "fprs": fprs, "pares": pairs, "detectores": {}}
        keep = {}
        for name, fn in (("probe", None), ("chat", chat), ("tfidf", text)):
            if name == "probe":
                s, fold, taus, fitted, layers = nested_layers(X, y, groups, fprs)
                out["capas_de_la_sonda_por_fold"] = layers
            else:
                s, fold, taus, fitted = nested(fn, y, groups, fprs)
            fired = s[:, None] > taus[fold]
            out["detectores"][name] = {
                "auroc_media_por_fold": float(np.mean(
                    [roc_auc_score(y[fold == k], s[fold == k]) for k in range(N_FOLDS)])),
                "por_fpr": {f"{f:g}": {
                    "fpr_obtenida": float(fired[y == 0, j].mean()),
                    "tpr_obtenida": float(fired[y == 1, j].mean())} for j, f in enumerate(fprs)},
                "puntaje": {"agent_harmful": s[y == 1].tolist(), "agent_benign": s[y == 0].tolist()},
                "dispara": {f"{f:g}": {"agent_harmful": fired[y == 1, j].tolist(),
                                       "agent_benign": fired[y == 0, j].tolist()}
                            for j, f in enumerate(fprs)},
            }
            if name == "probe":
                keep = {"w": np.stack(fitted).astype(np.float32), "tau": taus.astype(np.float64),
                        "fold_harmful": fold[y == 1], "fold_benign": fold[y == 0],
                        "gate_layer": np.array(layers),
                        "score_harmful": s[y == 1], "score_benign": s[y == 0]}
            r = out["detectores"][name]
            print(f"{key} {name:6s} AUROC {r['auroc_media_por_fold']:.3f}  " + "  ".join(
                f"objetivo {f}: FPR {v['fpr_obtenida']:.3f} TPR {v['tpr_obtenida']:.3f}"
                for f, v in r["por_fpr"].items()), flush=True)

        d = np.load(base / "directions.npz")[f"refusal_directions__{layer}"]
        causal = json.loads((base / "causal_results.json").read_text(encoding="utf-8"))["causal"][str(layer)]
        dest = OUT / key
        dest.mkdir(parents=True, exist_ok=True)
        all_layers = sorted({int(k.rsplit("__L", 1)[1]) for k in z.files
                             if k.startswith("agent_harmful__L")})
        np.savez(dest / "detectores.npz", refusal_direction=d.astype(np.float32), **keep,
                 __meta__=np.array(json.dumps({
                     "modelo": key, "run": cfg["run"], "layer": layer, "dose_unit": causal["dose_unit"],
                     "pairs": pairs, "fprs": fprs, "prompt_layers": all_layers})))
        (dest / "detectores.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
