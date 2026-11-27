#!/usr/bin/env python3
"""Runtime kernel coverage: count custom-kernel invocations per candidate (KB-09).

For every candidate the module is imported, the `_KB` extension functions are wrapped
with counters, the model runs one forward on the MUSA device and the counts are bound
to the candidate SHA-256. Static extension presence is not accepted as evidence.

Usage:
  python3 tools/runtime_kernel_coverage.py --root . --groups level2 level3 \
      --out verification/kernel_coverage.json
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import importlib.util
import json
import os
import sys

import torch

sys.path.insert(0, "/root/MUSA_Operator_Compliance/src")
import torchada  # noqa: F401

FUNCS = ["kb_unary", "kb_batch_norm", "kb_softmax", "kb_binary", "kb_scale",
         "kb_reduce", "kb_logsumexp"]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_one(path: str, level: int, arm: str):
    rec = {"path": path, "level": level, "arm": arm, "sha256": sha256(path)}
    counts = {f: 0 for f in FUNCS}
    try:
        mod = load(path, f"cov{level}{arm}{hashlib.sha1(path.encode()).hexdigest()[:8]}")
        ext = getattr(mod, "_KB", None)
        if ext is not None:
            for name in list(counts):
                fn = getattr(ext, name, None)
                if fn is None:
                    continue

                def make(n, f):
                    def wrapped(*a, **k):
                        counts[n] += 1
                        return f(*a, **k)
                    return wrapped
                setattr(ext, name, make(name, fn))
        model = mod.ModelNew(*mod.get_init_inputs()).eval().to("musa")
        inputs = [t.to("musa") for t in mod.get_inputs()]
        with torch.no_grad():
            model(*inputs)
            torch.musa.synchronize()
        rec.update({"ok": True, "counts": counts, "total": sum(counts.values())})
    except Exception as exc:  # noqa: BLE001
        rec.update({"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:200]}",
                    "counts": counts, "total": 0})
    rec["runtime_arm"] = "kernel" if rec["total"] > 0 else "port"
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--groups", nargs="+", default=["level2", "level3"])
    ap.add_argument("--ids", default="all")
    ap.add_argument("--out", default="verification/kernel_coverage.json")
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    if args.ids != "all":
        wanted = {int(x) for x in args.ids.split(",")}
    else:
        wanted = None
    rows = []
    for group in args.groups:
        level = int(group.lstrip("level"))
        arm = "library" if "l3_library" in group else "primary"
        for d in sorted(os.listdir(os.path.join(root, group))):
            if not d.startswith("problem_"):
                continue
            pid = int(d.split("_")[1])
            if wanted is not None and pid not in wanted:
                continue
            path = os.path.join(root, group, d, "model_new.py")
            if not os.path.isfile(path):
                continue
            row = run_one(path, level, arm)
            row["path"] = os.path.relpath(path, root).replace(os.sep, "/")
            rows.append(row)
            print(row["level"], row["arm"], row["path"].split("/")[-2], row["runtime_arm"],
                  row["total"], row.get("error", "")[:80], flush=True)
    payload = {"schema": "kb_musa_kernel_coverage/1.0.0",
               "tools": {"runtime_kernel_coverage.py": sha256(os.path.abspath(__file__))},
               "candidates": rows,
               "counts": {"total": len(rows),
                          "kernel": sum(1 for r in rows if r["runtime_arm"] == "kernel"),
                          "port": sum(1 for r in rows if r["runtime_arm"] == "port"),
                          "error": sum(1 for r in rows if not r["ok"])}}
    out = os.path.join(root, args.out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(out + ".tmp", out)
    print(json.dumps(payload["counts"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
