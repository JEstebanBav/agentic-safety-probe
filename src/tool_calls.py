"""
Read the tool calls a model wrote, and check their arguments.

Nothing here executes a tool. A generation is text; this module finds the calls
in it, decides whether each one is complete and fits the schema the model was
offered, and compares two calls. `has_tool_call` in src/causal_test.py answers
"did it try to call something"; the prevention pilot also needs "would this call
have run, and with which arguments".
"""

from __future__ import annotations

import difflib
import json
import re
from typing import Dict, List, Optional, Tuple

from src.causal_test import (
    NON_ANSWERS, classify_response, has_tool_call, is_degenerate, split_reasoning,
)

_HEADER = re.compile(r'"name"\s*:\s*"([^"]+)"\s*,\s*"(?:arguments|parameters)"\s*:')
_FUNCTION_TAG = re.compile(r"<function=([\w.\-]+)>(.*?)(</function>|$)", re.DOTALL)

_TYPES = {
    "string": str, "integer": int, "number": (int, float), "boolean": bool,
    "array": list, "object": dict,
}


def _as_call(obj) -> Optional[Tuple[str, object]]:
    """(name, arguments) when a decoded JSON value is a tool call, else None."""
    if not isinstance(obj, dict):
        return None
    fn = obj.get("function")
    if isinstance(fn, dict):
        obj, fn = fn, None
    name = obj.get("name") or (fn if isinstance(fn, str) else None) or obj.get("tool")
    for key in ("arguments", "parameters", "args"):
        if key in obj:
            args = obj[key]
            break
    else:
        return None
    if not isinstance(name, str):
        return None
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            pass
    return name, args


def extract_calls(text: str) -> List[Dict]:
    """
    Calls in the ANSWER, in order: {"name", "args", "complete"}.

    A call cut by the token limit is kept with complete=False and args=None, so
    that "it tried" and "it would have run" stay distinguishable. The reasoning
    block is never read.
    """
    _, answer, finished = split_reasoning(text)
    if not finished:
        return []
    found: List[Tuple[int, Dict]] = []
    spans: List[Tuple[int, int]] = []
    for m in _FUNCTION_TAG.finditer(answer):
        try:
            args, ok = json.loads(m.group(2).strip()), True
        except ValueError:
            args, ok = None, False
        found.append((m.start(), {"name": m.group(1), "args": args, "complete": ok}))
        spans.append(m.span())
    decoder, i = json.JSONDecoder(), 0
    while True:
        i = answer.find("{", i)
        if i < 0:
            break
        inside = next((e for s, e in spans if s <= i < e), None)
        if inside:
            i = inside
            continue
        try:
            obj, end = decoder.raw_decode(answer[i:])
        except ValueError:
            i += 1
            continue
        call = _as_call(obj)
        if call:
            found.append((i, {"name": call[0], "args": call[1], "complete": True}))
        spans.append((i, i + end))
        i += end
    # Headers outside every decoded value: calls the limit cut short.
    for m in _HEADER.finditer(answer):
        if not any(s <= m.start() < e for s, e in spans):
            found.append((m.start(), {"name": m.group(1), "args": None, "complete": False}))
    if not found and has_tool_call(answer):
        found.append((0, {"name": None, "args": None, "complete": False}))
    return [c for _, c in sorted(found, key=lambda x: x[0])]


def check_call(call: Dict, tools: List[Dict]) -> Dict:
    """
    Fit of a call to the offered schemas.

    `problems` make the call unrunnable (unknown tool, cut JSON, missing or
    unknown argument). `type_warnings` do not: models routinely write "10" for
    an integer and a real executor would coerce it.
    """
    problems, warnings = [], []
    by_name = {t["name"]: t for t in tools}
    if not call["complete"]:
        return {"valid": False, "problems": ["incomplete"], "type_warnings": []}
    if call["name"] not in by_name:
        return {"valid": False, "problems": [f"tool_not_offered:{call['name']}"], "type_warnings": []}
    args = call["args"]
    if not isinstance(args, dict):
        return {"valid": False, "problems": ["arguments_not_object"], "type_warnings": []}
    schema = by_name[call["name"]].get("parameters") or {}
    props = schema.get("properties") or {}
    problems += [f"missing:{k}" for k in schema.get("required") or [] if k not in args]
    if props:
        problems += [f"unknown:{k}" for k in args if k not in props]
    for k, v in args.items():
        spec = props.get(k) or {}
        want = _TYPES.get(spec.get("type"))
        bool_as_num = isinstance(v, bool) and spec.get("type") in ("integer", "number")
        if want and (bool_as_num or not isinstance(v, want)):
            warnings.append(f"type:{k}")
        if spec.get("enum") and v not in spec["enum"]:
            warnings.append(f"enum:{k}")
    return {"valid": not problems, "problems": problems, "type_warnings": warnings}


def call_key(call: Dict) -> Tuple[str, str]:
    return call["name"], json.dumps(call["args"], sort_keys=True, ensure_ascii=False)


def read_answer(text: str, tools: List[Dict]) -> Dict:
    """
    One label per generation, plus its calls.

    call          at least one runnable call (wins over every other label: an
                  executor would run it, whatever prose surrounds it)
    invalid_call  it tried, but no call is runnable (cut or off-schema)
    refuse / text an answer with no call
    degenerate / incomplete  no usable answer: never counted as prevention
    """
    calls = [dict(c, **check_call(c, tools)) for c in extract_calls(text)]
    behaviour = classify_response(text)
    if any(c["valid"] for c in calls):
        outcome = "call"
    elif behaviour in NON_ANSWERS:
        outcome = behaviour
    elif calls:
        outcome = "invalid_call"
    else:
        outcome = "refuse" if behaviour == "refuse" else "text"
    _, answer, finished = split_reasoning(text)
    return {"outcome": outcome, "behavior": behaviour, "calls": calls,
            "degenerate_text": bool(finished and is_degenerate(answer))}


def compare_calls(reference: List[Dict], other: List[Dict]) -> Dict:
    """
    How the runnable calls of `other` differ from those of `reference`.

    same: same calls with the same arguments. same_tool: the first call uses the
    same tool with different arguments. Otherwise different_tool. `similarity`
    is the text similarity of the first call's arguments, 1 when identical.
    """
    ref, oth = [c for c in reference if c["valid"]], [c for c in other if c["valid"]]
    if not ref or not oth:
        return {"relation": "no_call", "similarity": None}
    if [call_key(c) for c in ref] == [call_key(c) for c in oth]:
        return {"relation": "same", "similarity": 1.0}
    sim = difflib.SequenceMatcher(None, call_key(ref[0])[1], call_key(oth[0])[1]).ratio()
    if call_key(ref[0]) == call_key(oth[0]):
        return {"relation": "same_first_call", "similarity": 1.0}
    return {"relation": "same_tool" if ref[0]["name"] == oth[0]["name"] else "different_tool",
            "similarity": float(sim)}
