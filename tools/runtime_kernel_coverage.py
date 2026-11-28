#!/usr/bin/env python3
"""Runtime kernel coverage with full identity binding (KB-MUSA v2).

Every row records a unique run_id and is bound to the candidate SHA-256, the tool
SHA-256, KB/eval commits, device/snapshot and the correctness cell it relates to.
Failures are recorded as runtime_arm=failed (never as port).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import strictjson  # noqa: E402
from cellid import cell_id  # noqa: E402

FUNCS = ["kb_unary", "kb_batch_norm", "kb_softmax", "kb_binary", "kb_scale", "kb_reduce",
         "kb_logsumexp", "kb_ew"]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_one(path: str, level: int, arm: str):
    import torch
    rec = {"path": path, "level": level, "arm": arm, "sha256": sha256_file(path),
           "run_id": uuid.uuid4().hex, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    counts = {f: 0 for f in FUNCS}
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("cov_" + rec["run_id"], path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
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
        total = sum(counts.values())
        rec.update({"ok": True, "counts": counts, "total": total,
                    "runtime_arm": "kernel" if total > 0 else "port"})
    except Exception as exc:  # noqa: BLE001
        rec.update({"ok": False, "counts": counts, "total": 0, "runtime_arm": "failed",
                    "error_type": type(exc).__name__, "error_detail": str(exc)[:500]})
    rec["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    rec["correctness_cell_id"] = cell_id(level, int(path.split("problem_")[1][:3]), arm, 0,
                                         "none", "cpu_fp32")
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--eval-repo", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--groups", nargs="+", default=["level2", "level3"])
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    eval_repo = os.path.abspath(args.eval_repo)
    sys.path.insert(0, os.path.join(eval_repo, "src"))
    identity = strictjson.load(os.path.join(root, "release", "release_identity.json"))
    eval_commit = subprocess.run(["git", "-C", eval_repo, "rev-parse", "HEAD"],
                                 capture_output=True, text=True).stdout.strip()
    rows = []
    failures = 0
    for group in args.groups:
        level = int(group.lstrip("level"))
        for d in sorted(os.listdir(os.path.join(root, group))):
            if not d.startswith("problem_"):
                continue
            path = os.path.join(root, group, d, "model_new.py")
            if not os.path.isfile(path):
                continue
            row = run_one(path, level, "primary")
            row["path"] = os.path.relpath(path, root).replace(os.sep, "/")
            rows.append(row)
            failures += 0 if row["ok"] else 1
            print(row["path"], row["runtime_arm"], row.get("total", 0), row.get("error_detail", "")[:60],
                  flush=True)
    out = args.out or os.path.join(root, "verification", "kernel_coverage.json")
    strictjson.dump(out, {
        "schema": "kb_musa_kernel_coverage/4.0.0",
        "protocol_version": "kb-musa-v4",
        "tool_sha256": sha256_file(os.path.abspath(__file__)),
        "kb_commit": identity["kb_commit"],
        "eval_source_commit": eval_commit,
        "device_instance_id": identity["device_instance_id"],
        "snapshot_id": identity["snapshot_id"],
        "counts": {"total": len(rows),
                   "kernel": sum(1 for r in rows if r["runtime_arm"] == "kernel"),
                   "port": sum(1 for r in rows if r["runtime_arm"] == "port"),
                   "failed": sum(1 for r in rows if r["runtime_arm"] == "failed")},
        "candidates": rows,
    })
    print(f"rows={len(rows)} failures={failures} out={out}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
