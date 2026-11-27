#!/usr/bin/env python3
"""Generate a SHA-256 index for private evidence trees (KB-02).

Usage:
  python3 tools/gen_evidence_index.py --base /root/MUSA_Operator_Eval_Private/evidence \
      --roots kb_musa_v2 kb_musa_audit --out /root/MUSA_Operator_Eval_Private/evidence/KB_MUSA_INDEX.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    base = os.path.abspath(args.base)
    entries = []
    for root in args.roots:
        root_abs = os.path.join(base, root)
        if not os.path.isdir(root_abs):
            raise SystemExit(f"missing evidence root: {root_abs}")
        for dirpath, _dirnames, filenames in os.walk(root_abs):
            for name in sorted(filenames):
                path = os.path.join(dirpath, name)
                rel = os.path.relpath(path, base).replace(os.sep, "/")
                entries.append({"path": rel, "bytes": os.path.getsize(path), "sha256": sha256(path)})
    entries.sort(key=lambda e: e["path"])
    payload = {
        "schema": "kb_musa_evidence_index/1.0.0",
        "generated_by": "tools/gen_evidence_index.py",
        "roots": args.roots,
        "counts": {"files": len(entries), "bytes": sum(e["bytes"] for e in entries)},
        "files": entries,
    }
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, args.out)
    print(json.dumps(payload["counts"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
