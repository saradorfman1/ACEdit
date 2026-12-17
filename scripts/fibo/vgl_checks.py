"""Mechanical VGL-chain checks shared by the upsampler (to trigger repair
turns) and build_vgl_chain_manifest.py's consistency report."""

from __future__ import annotations

import json
import re
from difflib import SequenceMatcher

# Validation "identity" edits ("Keep the image exactly as it is. Do not change
# anything."): the correct caption is the previous one, copied verbatim.
IDENTITY = re.compile(r"keep the image exactly as it is|do not change anything", re.I)


def is_identity(instruction: str) -> bool:
    return bool(IDENTITY.search(instruction))


REMOVAL_WORDS = re.compile(r"\b(remove|delete|erase|get rid|take out|replace|without)\b", re.I)


def _desc(obj: dict) -> str:
    return (obj.get("description") or "")[:60].lower()


def _full(obj: dict) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False).lower()


def _ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def dropped_objects(prev: dict, cur: dict, instruction: str) -> list[dict]:
    """Objects of `prev` missing from `cur` although `instruction` removes nothing.

    An object counts as kept if some object of `cur` has a similar description
    (ratio > 0.5) or is similar as a whole (> 0.8; catches an object whose
    description the edit rewrote). Calibrated on the Qwen3.5-9B train chains:
    rewritten objects score 0.81-0.89 whole-object, swapped-out ones 0.45-0.77.
    """
    if REMOVAL_WORDS.search(instruction):
        return []
    cur_objs = cur.get("objects", [])
    cur_desc, cur_full = [_desc(o) for o in cur_objs], [_full(o) for o in cur_objs]
    lost = []
    for o in prev.get("objects", []):
        d, f = _desc(o), _full(o)
        if any(_ratio(d, c) > 0.5 for c in cur_desc) or any(_ratio(f, c) > 0.8 for c in cur_full):
            continue
        lost.append(o)
    return lost
