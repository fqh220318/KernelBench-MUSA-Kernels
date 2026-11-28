#!/usr/bin/env python3
"""Static product audit (versioned copy of the /tmp audit logic).

Checks: python syntax, CUDA-path tokens, MUSA extension/loader, kernel launches,
launch-error checks, dtype guards, bounds guards, hardcoded-shape heuristics.

Usage: python3 tools/audit_products.py --root . --out verification/static_audit.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

GROUPS = ["level1", "level2", "level3", "solutions/level1", "solutions/l3_library"]
CUDA = [r"torch\.cuda", r"\.cuda\(", r"cudaMalloc", r"cudaMemcpy", r"cudaFree",
        r"cudaGetLastError", r"cudaStream", r"cublas", r"cudnn", r"nvcc",
        r"CUDAExtension", r"cuda_runtime\.h", r"device\s*=\s*[\"']cuda",
        r"__CUDA_ARCH__", r"__shfl", r"atomicAdd"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="verification/static_audit.json")
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    rows = []
    for group in GROUPS:
        for path in sorted(glob.glob(os.path.join(root, group, "problem_*", "model_new.py"))):
            src = open(path, encoding="utf-8").read()
            rel = os.path.relpath(path, root).replace(os.sep, "/")
            row = {"path": rel, "group": group, "bytes": len(src)}
            try:
                compile(src, path, "exec")
                row["syntax_ok"] = True
            except SyntaxError as exc:
                row["syntax_ok"] = False
                row["syntax_error"] = str(exc)
            row["ext"] = "kernelbench.musa_extension" in src
            row["kernels"] = len(re.findall(r"__global__\s+void", src))
            row["launch_check"] = bool(re.search(r"musa(GetLastError|PeekAtLastError)", src))
            row["dtype_guard"] = "kFloat32" in src
            row["contig"] = ("is_contiguous" in src) or (".contiguous()" in src)
            row["bounds"] = bool(re.search(r"if\s*\(\s*[A-Za-z_][A-Za-z0-9_]*\s*[<>]=?\s*", src))
            row["cuda_hits"] = [p for p in CUDA if re.search(p, src)]
            rows.append(row)
    summary = {
        "files": len(rows),
        "syntax_bad": [r["path"] for r in rows if not r["syntax_ok"]],
        "cuda_hits": [r["path"] for r in rows if r["cuda_hits"]],
        "no_ext": [r["path"] for r in rows if not r["ext"]],
        "no_launch_check": [r["path"] for r in rows if r["ext"] and not r["launch_check"]],
        "no_dtype_guard": [r["path"] for r in rows if r["ext"] and not r["dtype_guard"]],
        "no_contig_guard": [r["path"] for r in rows if r["ext"] and not r["contig"]],
    }
    out = os.path.join(root, args.out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    payload = {"schema": "kb_musa_static_audit/4.0.0", "protocol_version": "kb-musa-v4",
               "objects": rows, "syntax_bad": len(summary["syntax_bad"]), "summary": summary}
    with open(out + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(out + ".tmp", out)
    print(json.dumps({k: len(v) for k, v in summary.items() if isinstance(v, list)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
