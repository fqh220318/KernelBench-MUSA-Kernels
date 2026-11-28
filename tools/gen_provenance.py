#!/usr/bin/env python3
"""Generate release/provenance.json for every candidate/baseline file.

Each object records: path, object_type, level/problem, upstream source (project/path/
sha256/commit), generator tool + source commit, modifications, license, and notes.

Usage:
  python3 tools/gen_provenance.py --root . \
      --upstream-root /root/KernelBench-8d03771 \
      --legacy-root /root/MUSA_Operator_Compliance/KernelBench/level1_musa \
      --upstream-commit 8d037710795d00fb23b58a8d43d033ea8f44038e \
      --source-commit <kb repo commit> \
      --out release/provenance.json
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re

THIRD_PARTY = {
    29: {"component": "Swin Transformer", "license": "MIT"},
    30: {"component": "Swin Transformer", "license": "MIT"},
    43: {"component": "minGPT", "license": "MIT"},
    44: {"component": "minGPT", "license": "MIT"},
    46: {"component": "NetVLAD", "license": "Apache-2.0"},
    47: {"component": "NetVLAD", "license": "Apache-2.0"},
    50: {"component": "minGPT", "license": "MIT"},
}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def upstream_file(upstream_root: str, level: int, pid: int) -> str | None:
    pattern = os.path.join(upstream_root, "KernelBench", f"level{level}", f"{pid}_*.py")
    hits = sorted(glob.glob(pattern))
    return hits[0] if hits else None


def legacy_file(legacy_root: str, pid: int) -> str | None:
    for cand in (os.path.join(legacy_root, f"problem_{pid}"), os.path.join(legacy_root, f"problem_{pid:03d}")):
        for name in ("model_new.py", "solution.py"):
            p = os.path.join(cand, name)
            if os.path.isfile(p):
                return p
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--upstream-root", required=True)
    ap.add_argument("--legacy-root", required=True)
    ap.add_argument("--upstream-commit", required=True)
    ap.add_argument("--source-commit", default="unknown")
    ap.add_argument("--out", default="release/provenance.json")
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    objects = []

    def add(path, object_type, level, pid, upstream_path, generator, modifications, license_, notes):
        entry = {
            "path": os.path.relpath(path, root).replace(os.sep, "/"),
            "object_type": object_type,
            "level": level,
            "problem_id": pid,
            "candidate_sha256": sha256(path),
            "upstream_source": {
                "project": "KernelBench" if upstream_path else "unknown",
                "commit": args.upstream_commit if upstream_path else None,
                "path": os.path.relpath(upstream_path, args.upstream_root) if upstream_path else None,
                "sha256": sha256(upstream_path) if upstream_path else None,
            },
            "generator": generator,
            "modifications": modifications,
            "license": license_,
            "third_party": THIRD_PARTY.get(pid) if level == 3 else None,
            "notes": notes,
        }
        objects.append(entry)

    # L1 primary (100) + superseded notes for 27/33
    for p in sorted(glob.glob(os.path.join(root, "level1", "problem_*", "model_new.py"))):
        pid = int(os.path.basename(os.path.dirname(p)).split("_")[1])
        legacy = legacy_file(args.legacy_root, pid)
        notes = ["legacy DeepSeek API output; generation model/decoding parameters unknown"]
        if pid in (27, 33):
            notes.append("superseded by solutions/level1/problem_%03d (selected repair candidate)" % pid)
        add(p, "primary_candidate", 1, pid, None, {"tool": None, "source_commit": None},
            "legacy candidate copied into this repository; not regenerated",
            "unknown (legacy)",
            "; ".join(notes))
        if legacy:
            objects[-1]["upstream_source"] = {
                "project": "MUSA_Operator_Compliance_legacy",
                "commit": None,
                "path": os.path.relpath(legacy, args.legacy_root),
                "sha256": sha256(legacy),
            }
    # solutions/level1 repairs
    for p in sorted(glob.glob(os.path.join(root, "solutions", "level1", "problem_*", "model_new.py"))):
        pid = int(os.path.basename(os.path.dirname(p)).split("_")[1])
        up = upstream_file(args.upstream_root, 1, pid)
        add(p, "repair_candidate", 1, pid, up, {"tool": "hand-written", "source_commit": args.source_commit},
            "new implementation written for this repository (MUSA kernel / eval semantics)",
            "MIT (this repository)",
            "selected candidate for L1 problem %d" % pid)
    # L2 primary
    for p in sorted(glob.glob(os.path.join(root, "level2", "problem_*", "model_new.py"))):
        pid = int(os.path.basename(os.path.dirname(p)).split("_")[1])
        up = upstream_file(args.upstream_root, 2, pid)
        add(p, "primary_candidate", 2, pid, up,
            {"tool": "tools/gen_l2_ops.py", "source_commit": args.source_commit},
            "full-model copy; activation/BatchNorm modules and inline F.*/softmax replaced by MUSA kernels; heavy ops on library path",
            "MIT (KernelBench derivative)", "selected candidate")
    # L3 primary
    for p in sorted(glob.glob(os.path.join(root, "level3", "problem_*", "model_new.py"))):
        pid = int(os.path.basename(os.path.dirname(p)).split("_")[1])
        up = upstream_file(args.upstream_root, 3, pid)
        add(p, "primary_candidate", 3, pid, up,
            {"tool": "tools/gen_l3.py", "source_commit": args.source_commit},
            "full-model port; activation/BN module kernels; inline F.*/softmax kernels; MHA/Transformer fast paths bypassed",
            "MIT (KernelBench derivative)", "selected candidate")
    # L3 library baselines
    for p in sorted(glob.glob(os.path.join(root, "solutions", "l3_library", "problem_*", "model_new.py"))):
        pid = int(os.path.basename(os.path.dirname(p)).split("_")[1])
        up = upstream_file(args.upstream_root, 3, pid)
        add(p, "library_baseline", 3, pid, up,
            {"tool": "tools/gen_l3.py --variant library", "source_commit": args.source_commit},
            "class rename only; library-dispatch baseline arm",
            "MIT (KernelBench derivative)", "L3 library baseline arm (not a custom-kernel candidate)")
    payload = {
        "schema": "kb_musa_provenance/3.0.0",
        "generated_by": "tools/gen_provenance.py",
        "source_commit": args.source_commit,
        "upstream": {
            "kernelbench": {
                "project": "KernelBench",
                "repo": "https://github.com/ScalingIntelligence/KernelBench",
                "commit": args.upstream_commit,
                "license": "MIT",
            },
            "third_party": {
                "Swin Transformer": {"license": "MIT", "files": [29, 30]},
                "minGPT": {"license": "MIT", "files": [43, 44, 50]},
                "NetVLAD": {"license": "Apache-2.0", "files": [46, 47]},
            },
        },
        "objects": objects,
    }
    os.makedirs(os.path.dirname(os.path.join(root, args.out)) or ".", exist_ok=True)
    out = os.path.join(root, args.out)
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, out)
    print(json.dumps({"objects": len(objects), "out": args.out}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
