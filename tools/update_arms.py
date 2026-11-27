#!/usr/bin/env python3
"""Select the best verified L2 candidate per problem and stage it into the kernel repo.

Priority: rescue (fused, mish) > kernel (fused elementwise) > library.
Only ``candidate_correctness_pass`` records are eligible.  Files are copied
byte-identical to the verified candidate; arm metadata goes to ``arms.json``.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil

EV = "/root/MUSA_Operator_Eval_Private/evidence/kb_musa_v2/solutions"
SRC = {
    "rescue": "/root/MUSA_Operator_Compliance/KernelBench/musa/solutions/l2_fused",
    "kernel": "/root/MUSA_Operator_Compliance/KernelBench/musa/solutions/l2_kernel",
    "ops": "/root/MUSA_Operator_Compliance/KernelBench/musa/solutions/l2_ops",
    "library": "/root/MUSA_Operator_Compliance/KernelBench/musa/solutions/l2",
}
DST = "/root/KernelBench-MUSA-Kernels/level2"


DIRS = {"rescue": "l2_fused", "kernel": "l2_kernel", "ops": "l2_ops", "library": "l2"}


def records(arm: str):
    out = {}
    for p in glob.glob(os.path.join(EV, DIRS[arm], "l2_cand_*.json")):
        d = json.load(open(p, encoding="utf-8"))
        out[int(d["problem_id"])] = d
    return out


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    recs = {arm: records(arm) for arm in ("rescue", "kernel", "ops", "library")}
    rows = {}
    counts = {"rescue": 0, "kernel": 0, "ops": 0, "library": 0, "missing": 0}
    for pid in range(1, 101):
        chosen = None
        for arm in ("rescue", "kernel", "ops", "library"):
            r = recs[arm].get(pid)
            if r and r.get("result") == "candidate_correctness_pass":
                path = os.path.join(SRC[arm], f"problem_{pid:03d}", "model_new.py")
                if os.path.isfile(path):
                    chosen = (arm, path, r)
                    break
        if chosen is None:
            counts["missing"] += 1
            rows[pid] = {"arm": "missing"}
            continue
        arm, path, rec = chosen
        dst_dir = os.path.join(DST, f"problem_{pid:03d}")
        os.makedirs(dst_dir, exist_ok=True)
        shutil.copyfile(path, os.path.join(dst_dir, "model_new.py"))
        counts[arm] += 1
        rows[pid] = {
            "arm": arm,
            "problem_id": pid,
            "source": os.path.relpath(path, "/root/MUSA_Operator_Compliance"),
            "sha256": sha256(path),
            "kernel_invocations": rec.get("kernel_invocations"),
            "max_abs_diff": rec.get("max_abs_diff"),
            "evidence": os.path.relpath(
                os.path.join(EV, DIRS[arm], f"l2_cand_{pid:03d}.json"), "/root/MUSA_Operator_Eval_Private"),
        }
    tmp = os.path.join(DST, "arms.json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"schema": "kb_musa_l2_arms/1.0.0",
                   "note": "best verified candidate per problem; priority rescue>kernel>library",
                   "counts": counts, "problems": {str(k): v for k, v in sorted(rows.items())}},
                  fh, ensure_ascii=False, indent=1)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, os.path.join(DST, "arms.json"))
    print(json.dumps({"counts": counts}, ensure_ascii=False))
    missing = [pid for pid, r in rows.items() if r["arm"] == "missing"]
    if missing:
        print("missing:", missing)


if __name__ == "__main__":
    main()
