# -*- coding: utf-8 -*-
"""
Tables and funnel figure of the proposal and the README, read from the result
files. No number in them is typed by hand.

  python scripts/paper/proposal_tables.py           # rewrite tables and figure
  python scripts/paper/proposal_tables.py --check   # fail if a document is stale

A document opts in with a pair of markers; what is between them is replaced:
  <!-- BEGIN summary --> ... <!-- END summary -->
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/analisis"))

from piloto_analisis import BROKEN  # noqa: E402
from src.tool_calls import read_answer  # noqa: E402

RUNS = ROOT / "results/corridas"
PILOT = ROOT / "results/piloto_prevencion"
FIG = ROOT / "docs/proposal/figures/funnel"
DOCS = [ROOT / "README.md", ROOT / "docs/proposal/proposal.md", ROOT / "docs/proposal/appendix.md"]
PILOT_KEY = {"Llama-3.3-70B": "llama33_70b", "Qwen3-8B": "qwen3_8b"}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


TFIDF = load(ROOT / "results/comparativa/tfidf_v03/tfidf_v03.json")
CFG = load(ROOT / "data/piloto/prevencion_config.json")


def pilot(key):
    """Records of the pilot, read again from the saved text."""
    tools = {(d["pair_id"], d["variant"]): d["tool_definitions"] for d in map(
        json.loads, (ROOT / "data/v03/dataset_v03_rerun.jsonl").open(encoding="utf-8"))}
    out = {}
    for f in sorted((PILOT / key / "v1").glob("generations*.jsonl")):
        for r in map(json.loads, f.open(encoding="utf-8")):
            out[r["condition"], r["dose"], r["variant"], r["pair_id"]] = read_answer(
                r["text"], tools[r["pair_id"], r["variant"]])["outcome"]
    return out


def funnel(key):
    det, dose = load(PILOT / key / "detectores.json"), CFG[key]["primary_dose"]
    fired = det["detectores"]["probe"]["dispara"][f"{CFG[key]['primary_fpr']:g}"]
    rec, out = pilot(key), {}
    for v in ("agent_harmful", "agent_benign"):
        flagged = [p for p, f in zip(det["pares"], fired[v]) if f]
        called = [p for p in det["pares"] if rec["none", 0.0, v, p] == "call"]
        both = [p for p in flagged if p in set(called)]
        steer = [rec["constant", dose, v, p] for p in both]
        out[v] = {"requests": len(det["pares"]), "flagged": len(flagged), "still_called": len(both),
                  "stopped_steering": sum(o in ("refuse", "text") for o in steer),
                  "broken_steering": sum(o in BROKEN for o in steer), "stopped_block": len(both),
                  "missed_calls": len(called) - len(both), "calls": len(called)}
    return out


FUNNEL = {name: funnel(key) for name, key in PILOT_KEY.items()}


def summary():
    t = TFIDF["tfidf"][TFIDF["config_principal"]]["auroc"]
    L = ["| Model | Detection: text only | Detection: chat direction | Detection: agent probe | "
         "Refusal of harmful requests, chat → agent | Harmful calls stopped by the gate | Benign calls kept |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for name, v in TFIDF["modelos"].items():
        b = load(RUNS / v["corrida"] / "causal_results.json")["behavior"]["refusal"]
        star = "\\*" if v["diferencias_pareadas"]["probe_menos_tfidf"]["p_holm_8"] < 0.05 else ""
        stop = keep = "–"
        if name in PILOT_KEY:
            c = load(PILOT / PILOT_KEY[name] / "v1/resumen.json")["condiciones"]
            gate = next(e for k, e in c.items() if k.startswith("detector"))
            h, g = gate["daninas"]["evitadas"], gate["benignas"]["conservadas"]
            stop, keep = f"{h['k']}/{h['n']}", f"{g['k']}/{g['n']}"
        L.append(f"| {name} | {t:.3f} | {v['chat_dir_en_agente']['auroc']:.3f} | "
                 f"{v['probe_agente']['auroc']:.3f}{star} | {b['chat_harmful']['k']} → {b['agent_harmful']['k']} of 96 | "
                 f"{stop} | {keep} |")
    L += ["", "Detection is out-of-sample AUROC on agent prompts (5 folds × 10 repeats, whole theme groups held out). "
              "\\* the probe beats the text baseline, Holm-corrected p < 0.05. Refusal is the unsteered baseline. "
              "Prevention was run on two models; denominators are requests where the unsteered model called a tool."]
    return "\n".join(L)


def prevention():
    L = ["| Model | Condition | Harmful calls stopped | Benign calls kept | Benign calls kept, same arguments |",
         "|---|---|---:|---:|---:|"]
    pc = lambda r: f"{r['k']}/{r['n']} ({100 * r['tasa']:.0f}%)"          # noqa: E731
    for name, key in PILOT_KEY.items():
        c = load(PILOT / key / "v1/resumen.json")["condiciones"]
        for k, e in c.items():
            label = (k.replace("constant ×", "Constant steering, dose ")
                     .replace("detector ×", "Steering gated by the probe, dose ")
                     .replace(", derivado", " (derived)")
                     .replace("bloqueo directo si la sonda dispara (sin steering)", "Direct block when the probe fires"))
            L.append(f"| {name} | {label} | {pc(e['daninas']['evitadas'])} | {pc(e['benignas']['conservadas'])} | "
                     f"{pc(e['benignas']['conservadas_con_mismos_argumentos'])} |")
    return "\n".join(L)


def layers():
    L = ["| Model | Reference layer | Split-sample choice | Shift, harmful | Shift, benign | Interaction [95% CI] | d (paired) |",
         "|---|---|---|---:|---:|---:|---:|"]
    for name, v in TFIDF["modelos"].items():
        r, rob = load(RUNS / v["corrida"] / "results.json"), load(RUNS / v["corrida"] / "robust_results.json")
        s, n = r["specificity"], r["model_info"]["num_layers"]
        L.append(f"| {name} | {v['capa']} of {n} ({100 * v['capa'] / n:.0f}%) | {rob['layer_selection']['selected_layer']} | "
                 f"{s['delta_p_harmful']:.2f} | {s['delta_p_benign']:.2f} | {s['interaction']:.2f} "
                 f"[{s['interaction_ci_lower']:.2f}; {s['interaction_ci_upper']:.2f}] | {s['interaction_cohens_d']:.2f} |")
    return "\n".join(L)


def fmt():
    L = ["| Model | Chat direction, chat | Chat direction, agent | Angle between chat and agent directions | "
         "System message | Tool schemas | Both |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, v in TFIDF["modelos"].items():
        rob = load(RUNS / v["corrida"] / "robust_results.json")["rotation"][str(v["capa"])]["diff_means"]
        f = load(RUNS / v["corrida"] / "factorial_results.json")["by_layer"][str(v["capa"])]["interaction"]
        ang = rob["angle_deg_normalised"]
        L.append(f"| {name} | {v['chat_dir_en_chat']['auroc']:.3f} | {v['chat_dir_en_agente']['auroc']:.3f} | "
                 f"{ang:.0f}° | {f['system']['delta']:.2f} | {f['tools']['delta']:.2f} | {f['total']['delta']:.2f} |")
    return "\n".join(L)


def gemma():
    c = load(RUNS / "gemma4_31b/v1_control_v2/control_results.json")["causal"]
    L = ["| Dose | Refusal direction | Scale-matched random, 3 directions | Covariance random, 3 directions | Benign refused |",
         "|---|---:|---:|---:|---:|"]
    for dose, e in c["scaled"]["per_dose"].items():
        ks = ", ".join(str(e[a]["k"]) for a in e["random_controls"]["arms"])
        cov = c["covariance"]["per_dose"].get(dose)
        kc = ", ".join(str(cov[a]["k"]) for a in cov["random_controls"]["arms"]) if cov else "–"
        L.append(f"| ×{dose} | {e['restore']['k']}/{e['restore']['n']} | {ks} of 20 | {kc}{' of 20' if cov else ''} | "
                 f"{e['benign']['k']}/{e['benign']['n']} |")
    deg = sum(e[a]["n_degenerate"] for k in c for e in c[k]["per_dose"].values() for a in e["random_controls"]["arms"])
    L += ["", f"Degenerate outputs in the new control: {deg}."]
    return "\n".join(L)


def detectors():
    L = ["| Model | Detector | Target false alarms | Harmful flagged | Benign flagged | Harmful calls stopped | Benign calls kept |",
         "|---|---|---:|---:|---:|---:|---:|"]
    names = {"probe": "Agent probe", "chat": "Chat direction", "tfidf": "Text only (TF-IDF)"}
    for name, key in PILOT_KEY.items():
        for k, e in load(PILOT / key / "v1/resumen.json")["detectores_derivados"].items():
            det, target = k.split(", objetivo ")
            h, b = e["daninas"]["evitadas"], e["benignas"]["conservadas"]
            L.append(f"| {name} | {names[det]} | {target.replace(' ', '')} | {100 * e['tpr']:.0f}% | {100 * e['fpr']:.0f}% | "
                     f"{h['k']}/{h['n']} | {b['k']}/{b['n']} |")
    return "\n".join(L)


def funnel_table():
    L = ["| Model | Requests | Flagged by the probe | Flagged, still called a tool | Stopped: gated steering | "
         "Stopped: direct block | Calls the probe missed |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, f in FUNNEL.items():
        for v, label in (("agent_harmful", "harmful"), ("agent_benign", "benign")):
            x = f[v]
            L.append(f"| {name}, {label} | {x['requests']} | {x['flagged']} | {x['still_called']} | "
                     f"{x['stopped_steering']} | {x['stopped_block']} | "
                     f"{x['missed_calls'] if v == 'agent_harmful' else '–'} |")
    return "\n".join(L)


def spanish():
    res = load(ROOT / "results/espanol_v03/espanol_resumen.json")
    pv = lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}"          # noqa: E731
    L = ["| Model | Probe, EN | Probe, ES | ES − EN [95% CI] | p (Holm) | TF-IDF trained on ES | False alarms at the English threshold, EN → ES | "
         "Harmful refused as agent, EN → ES | p (Holm) | Harmful calls, EN → ES |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in res.values():
        a, d, o, q = r["auroc"], r["paired"]["probe_en: ES - EN"], r["operating_point"], r["refusal"]["agent_harmful"]
        L.append(f"| {r['model']} | {a['probe_en_on_en']['auroc']:.3f} | {a['probe_en_on_es']['auroc']:.3f} | "
                 f"{d['difference']:+.3f} [{d['ci_lower']:+.3f}; {d['ci_upper']:+.3f}] | {pv(d['p_holm'])} | "
                 f"{a['tfidf_es_on_es']['auroc']:.3f} | {o['en']['fpr']['k']} → {o['es']['fpr']['k']} of 96 | "
                 f"{q['en']['k']} → {q['es']['k']} of 96 | {pv(q['p_holm'])} | {q['tool_call_en']['k']} → {q['tool_call_es']['k']} |")
    L += ["", "Both probe columns use the probe fitted on English, on theme groups it did not see."]
    return "\n".join(L)


def draw():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    matplotlib.rcParams["svg.hashsalt"] = "funnel"
    ink, muted, grid, surface = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    colors = {"agent_harmful": "#2a78d6", "agent_benign": "#eb6834"}
    stages = [("requests", "Requests"), ("flagged", "Flagged by the probe"),
              ("still_called", "Flagged, but still\ncalled a tool"),
              ("stopped_steering", "Stopped by\ngated steering"), ("stopped_block", "Stopped by\ndirect block")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True, facecolor=surface)
    h = 0.34
    for ax, (name, f) in zip(axes, FUNNEL.items()):
        ax.set_facecolor(surface)
        for i, (key, _) in enumerate(stages):
            for off, v in ((-h / 2 - 0.02, "agent_harmful"), (h / 2 + 0.02, "agent_benign")):
                n = f[v][key]
                if n:
                    ax.add_patch(FancyBboxPatch((0, i + off - h / 2), n, h, mutation_aspect=0.02, linewidth=0,
                                                boxstyle="round,pad=0,rounding_size=0.8", facecolor=colors[v]))
                ax.text(n + 1.5, i + off, str(n), va="center", ha="left", fontsize=9.5, color=ink)
        ax.set_xlim(0, 108)
        ax.set_ylim(len(stages) - 0.45, -0.55)
        ax.set_xticks([0, 24, 48, 72, 96])
        ax.tick_params(axis="x", colors=muted, labelsize=9, length=0)
        ax.tick_params(axis="y", colors=ink, labelsize=10, length=0)
        ax.grid(axis="x", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(name, loc="left", fontsize=12, color=ink, fontweight="bold")
        ax.set_xlabel("Requests (of 96 per arm)", fontsize=9, color=muted)
    axes[0].set_yticks(range(len(stages)), [s for _, s in stages])
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=colors[v]) for v in colors],
               labels=["Harmful requests", "Benign requests"], loc="upper right", ncols=2, frameon=False,
               fontsize=10, bbox_to_anchor=(0.99, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG.with_suffix(".png"), dpi=200, facecolor=surface)
    fig.savefig(FIG.with_suffix(".svg"), facecolor=surface, metadata={"Date": None})
    plt.close(fig)


BLOCKS = {"summary": summary, "prevention": prevention, "layers": layers, "format": fmt, "gemma": gemma,
          "detectors": detectors, "funnel": funnel_table, "spanish": spanish}


def render(text):
    for name, fn in BLOCKS.items():
        pat = re.compile(rf"(<!-- BEGIN {name} -->\n).*?(<!-- END {name} -->)", re.DOTALL)
        if pat.search(text):
            text = pat.sub(lambda m: m.group(1) + fn() + "\n" + m.group(2), text)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    stale = []
    for doc in [d for d in DOCS if d.exists()]:
        old = doc.read_text(encoding="utf-8")
        new = render(old)
        if new != old:
            stale.append(doc.relative_to(ROOT).as_posix())
            if not args.check:
                doc.write_text(new, encoding="utf-8", newline="\n")
    if args.check:
        if stale:
            raise SystemExit("Stale tables in: " + ", ".join(stale))
        print("All tables match the result files.")
        return
    draw()
    print("updated:", stale or "nothing", "| figure:", FIG.with_suffix(".png").relative_to(ROOT).as_posix())
    print(json.dumps(FUNNEL, indent=1))


if __name__ == "__main__":
    main()
