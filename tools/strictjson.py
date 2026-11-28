"""Strict JSON helpers for the KB-MUSA v3 release control plane.

Input: reject duplicate keys, NaN/Infinity/-Infinity constants, and recursively
non-finite floats produced by overflow (e.g. 1e9999). Output: atomic UTF-8 writes
with allow_nan=False.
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


def loads(text: str):
    data = json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_pairs)
    check_finite(data)
    return data


def load(path: str):
    with open(path, encoding="utf-8") as fh:
        return loads(fh.read())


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
