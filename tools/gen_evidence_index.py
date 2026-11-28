#!/usr/bin/env python3
"""Generate EVIDENCE_INDEX.json for the formal evidence root (KB-MUSA v2)."""
from __future__ import annotations

import argparse
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import strictjson  # noqa: E402


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence-root", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    root = os.path.abspath(args.evidence_root)
    files = []
    for base, _dirs, names in os.walk(root):
        for name in sorted(names):
            path = os.path.join(base, name)
            rel = os.path.relpath(path, root).replace(os.sep, "/")
            if rel == "EVIDENCE_INDEX.json":
                continue
            files.append({"path": rel, "bytes": os.path.getsize(path), "sha256": sha256_file(path)})
    files.sort(key=lambda f: f["path"])
    out = args.out or os.path.join(root, "EVIDENCE_INDEX.json")
    strictjson.dump(out, {"schema": "kb_musa_evidence_index/3.0.0",
                          "protocol_version": "kb-musa-v3",
                          "files": files})
    print(f"files={len(files)} out={out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
