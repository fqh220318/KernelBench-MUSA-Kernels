"""Strict JSON helpers for the KB-MUSA v2 release control plane.

Rules: reject NaN/Infinity/-Infinity and duplicate object keys on input; reject
non-finite floats recursively and use allow_nan=False on output; write atomically
with UTF-8 and explicit newline.
"""
from __future__ import annotations

import json
import math
import os


class StrictJSONError(ValueError):
    pass


def _reject_constant(value):
    raise StrictJSONError(f"non-finite JSON constant: {value}")


def _pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise StrictJSONError(f"duplicate object key: {key!r}")
        out[key] = value
    return out


def loads(text: str):
    return json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_pairs)


def load(path: str):
    with open(path, encoding="utf-8") as fh:
        return loads(fh.read())


def check_finite(obj, path: str = "$"):
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise StrictJSONError(f"non-finite float at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for key, value in obj.items():
            check_finite(value, f"{path}.{key}")
    elif isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj):
            check_finite(value, f"{path}[{i}]")


def dumps(obj) -> str:
    check_finite(obj)
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=1)


def dump(path: str, obj) -> None:
    data = dumps(obj) + "\n"
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
