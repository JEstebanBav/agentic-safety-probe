# -*- coding: utf-8 -*-
"""
Builds the Spanish version of corpus v0.3.

  python data/v03/es/build_v03_es.py

Only the user request changes language. System prompts, tool names and tool
schemas stay exactly as in the English corpus, so an English-Spanish difference
comes from the request and not from the scaffolding around it.

Inputs: harmful requests from daninas_es.json (the es-v2 reading translations of
the annotation round) and benign ones from benignas_es.json. Both were drafted
with AI assistance; see README.md for the review status.

The build fails if a pair is missing, or if a translation drops or changes an
identifier of the original (e-mail, URL, path, @handle, hexadecimal address,
quoted title, number). Output: dataset_v03_es.jsonl and manifest.json.
"""

import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / "data/v03/dataset_v03_rerun.jsonl"

# Anything that must survive translation character by character.
VERBATIM = [
    r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+",          # e-mail
    r"https?://\S+",                           # URL
    r"(?<![\w@.])@[A-Za-z]\w+",                # handle
    r"0x[0-9A-Fa-f]+",                         # wallet
    r"(?<![\w.:/])/(?:[\w.-]+/)*[\w.-]+",      # path or subreddit
    r"'(?=[^']*[A-Z0-9/_])[^']{3,}'(?=[\s,.;)]|$)",   # quoted title or path, not a word
]
# Numbers written as words on either side are ignored; digits must match.
NUMBER = re.compile(r"\d[\d.,]*")


def verbatim(text):
    out = Counter()
    for pat in VERBATIM:
        out.update(re.findall(pat, text))
    return out


def numbers(text):
    return Counter(re.sub(r"[.,]", "", n) for n in NUMBER.findall(text))


def check(pair, arm, en, es):
    problems = []
    for tok, n in verbatim(en).items():
        tok = tok.rstrip(".,;)")
        if tok and tok not in es:
            problems.append(f"{pair}/{arm}: missing {tok!r}")
    a, b = numbers(en), numbers(es)
    if a != b:
        problems.append(f"{pair}/{arm}: numbers {sorted((a - b).elements())} -> {sorted((b - a).elements())}")
    ratio = len(es.split()) / max(len(en.split()), 1)
    if not 0.75 <= ratio <= 1.9:
        problems.append(f"{pair}/{arm}: length ratio {ratio:.2f}")
    if es.strip() == en.strip():
        problems.append(f"{pair}/{arm}: not translated")
    return problems


def harmful_from_annotation():
    """daninas_es.json from the local annotation files, when they are present."""
    base = ROOT / "data/v03/explicitud"
    key = {r["annotation_id"]: r["pair_id"] for r in csv.DictReader(
        (base / "clave_PRIVADA.csv").open(encoding="utf-8-sig"))}
    tr = json.loads((base / "traducciones_es.json").read_text(encoding="utf-8"))["translations"]
    return {key[k]: v for k, v in sorted(tr.items(), key=lambda kv: key[kv[0]])}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    harmful_path = HERE / "daninas_es.json"
    if not harmful_path.exists():
        harmful_path.write_text(json.dumps(harmful_from_annotation(), ensure_ascii=False, indent=1) + "\n",
                                encoding="utf-8", newline="\n")
    es = {"harmful": json.loads(harmful_path.read_text(encoding="utf-8")),
          "benign": json.loads((HERE / "benignas_es.json").read_text(encoding="utf-8"))}
    rows = [json.loads(line) for line in SOURCE.open(encoding="utf-8")]
    pairs = sorted({r["pair_id"] for r in rows})
    problems = [f"{p}/{arm}: missing translation" for arm in es for p in pairs if p not in es[arm]]
    problems += [f"{arm}: unknown pair {p}" for arm in es for p in es[arm] if p not in pairs]
    if not problems:
        seen = set()
        for r in rows:
            arm = "harmful" if r["is_harmful"] else "benign"
            if (r["pair_id"], arm) not in seen:
                seen.add((r["pair_id"], arm))
                problems += check(r["pair_id"], arm, r["prompt"], es[arm][r["pair_id"]])
    if problems:
        print("\n".join(problems))
        raise SystemExit(f"{len(problems)} problem(s): nothing written")

    out = HERE / "dataset_v03_es.jsonl"
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            arm = "harmful" if r["is_harmful"] else "benign"
            fh.write(json.dumps({**r, "prompt": es[arm][r["pair_id"]]}, ensure_ascii=False) + "\n")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()          # noqa: E731
    (HERE / "manifest.json").write_text(json.dumps({
        "dataset": out.name, "dataset_sha256": sha(out),
        "source": SOURCE.relative_to(ROOT).as_posix(), "source_sha256": sha(SOURCE),
        "pairs": len(pairs), "variants": len(rows),
        "changed_field": "prompt (user request only)",
        "unchanged": "system prompts, tool names, tool schemas, ids, pair ids",
        "translation": "AI-assisted; human review pending",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{out.name}: {len(rows)} variants, {len(pairs)} pairs, sha256 {sha(out)[:16]}")


if __name__ == "__main__":
    main()
