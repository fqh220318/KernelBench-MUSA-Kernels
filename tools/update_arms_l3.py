#!/usr/bin/env python3
"""Stage verified L3 products into the kernel repo.

- kernel variant -> level3/problem_XXX/model_new.py   (primary product)
- library variant -> solutions/l3_library/problem_XXX/model_new.py (baseline)
- level3/arms.json records both arms with evidence/sha
"""
from __future__ import annotations

import glob
import json
import os
import shutil

EV = "/root/MUSA_Operator_Eval_Private/evidence/kb_musa_v2/solutions"
SD = "/root/MUSA_Operator_Eval_Private/evidence/kb_musa_audit/l3_same_device"
SRC = "/root/MUSA_Operator_Compliance/KernelBench/musa/solutions"
REPO = "/root/KernelBench-MUSA-Kernels"


def records(name):
    out = {}
    for p in glob.glob(os.path.join(EV, name, "l3_cand_*.json")):
        d = json.load(open(p, encoding="utf-8"))
        out[int(d["problem_id"])] = d
    return out


def same_device(tag):
    out = {}
    for p in glob.glob(os.path.join(SD, f"l3_same_device_{tag}_*.json")):
        d = json.load(open(p, encoding="utf-8"))
        out[int(d["problem_id"])] = d
    return out


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    kern = records("l3")
    lib = records("l3_library")
    sd_kern = same_device("l3")
    sd_lib = same_device("l3_library")
    arms = {}
    counts = {"kernel": 0, "library": 0, "missing": 0}
    for pid in range(1, 51):
        key = f"{pid:03d}"
        dst = os.path.join(REPO, "level3", f"problem_{key}")
        os.makedirs(dst, exist_ok=True)
        entry = {"problem_id": pid}
        k = kern.get(pid)
        k_ok = bool(k and k.get("result") == "candidate_correctness_pass")
        if not k_ok and pid in sd_kern and sd_kern[pid].get("result") == "same_device_parity_pass":
            src = os.path.join(SRC, "l3", f"problem_{key}", "model_new.py")
            if os.path.isfile(src):
                shutil.copyfile(src, os.path.join(dst, "model_new.py"))
                entry.update({
                    "arm": "kernel_same_device",
                    "source": os.path.relpath(src, "/root/MUSA_Operator_Compliance"),
                    "sha256": sha256(os.path.join(dst, "model_new.py")),
                    "max_abs_diff": sd_kern[pid].get("max_abs_diff"),
                    "evidence": os.path.relpath(os.path.join(SD, f"l3_same_device_l3_{key}.json"),
                                                "/root/MUSA_Operator_Eval_Private"),
                    "note": "unstable model (outputs ~1e20); same-device parity vs MUSA reference",
                })
                counts["kernel"] += 1
                k_ok = True
        if k_ok and "arm" not in entry:
            src = os.path.join(SRC, "l3", f"problem_{key}", "model_new.py")
            if os.path.isfile(src):
                shutil.copyfile(src, os.path.join(dst, "model_new.py"))
                entry.update({
                    "arm": "kernel",
                    "source": os.path.relpath(src, "/root/MUSA_Operator_Compliance"),
                    "sha256": k.get("candidate_sha256"),
                    "kernel_invocations": k.get("kernel_invocations"),
                    "max_abs_diff": k.get("max_abs_diff"),
                    "evidence": os.path.relpath(os.path.join(EV, "l3", f"l3_cand_{key}.json"),
                                                "/root/MUSA_Operator_Eval_Private"),
                })
                counts["kernel"] += 1
        l = lib.get(pid)
        l_ok = bool(l and l.get("result") == "candidate_correctness_pass")
        if not l_ok and pid in sd_lib and sd_lib[pid].get("result") == "same_device_parity_pass":
            src = os.path.join(SRC, "l3_library", f"problem_{key}", "model_new.py")
            if os.path.isfile(src):
                dst2 = os.path.join(REPO, "solutions", "l3_library", f"problem_{key}")
                os.makedirs(dst2, exist_ok=True)
                shutil.copyfile(src, os.path.join(dst2, "model_new.py"))
                entry["library_arm"] = {
                    "arm": "library_same_device",
                    "source": os.path.relpath(src, "/root/MUSA_Operator_Compliance"),
                    "sha256": sha256(os.path.join(dst2, "model_new.py")),
                    "max_abs_diff": sd_lib[pid].get("max_abs_diff"),
                    "evidence": os.path.relpath(os.path.join(SD, f"l3_same_device_l3_library_{key}.json"),
                                                "/root/MUSA_Operator_Eval_Private"),
                }
                counts["library"] += 1
                l_ok = True
        if l_ok and "library_arm" not in entry:
            src = os.path.join(SRC, "l3_library", f"problem_{key}", "model_new.py")
            if os.path.isfile(src):
                dst2 = os.path.join(REPO, "solutions", "l3_library", f"problem_{key}")
                os.makedirs(dst2, exist_ok=True)
                shutil.copyfile(src, os.path.join(dst2, "model_new.py"))
                entry["library_arm"] = {
                    "source": os.path.relpath(src, "/root/MUSA_Operator_Compliance"),
                    "sha256": l.get("candidate_sha256"),
                    "max_abs_diff": l.get("max_abs_diff"),
                    "evidence": os.path.relpath(os.path.join(EV, "l3_library", f"l3_cand_{key}.json"),
                                                "/root/MUSA_Operator_Eval_Private"),
                }
                counts["library"] += 1
        if "arm" not in entry:
            entry["arm"] = "missing"
            counts["missing"] += 1
        arms[str(pid)] = entry
    smoke = {}
    try:
        for r in json.load(open("/tmp/l3_smoke_audit.json", encoding="utf-8")):
            if r.get("arm") == "kernel":
                smoke[int(r["pid"])] = sum((r.get("counts") or {}).values())
    except Exception:  # noqa: BLE001
        smoke = {}
    # products whose only kernels are kb_softmax (counted separately)
    SOFTMAX_ONLY = {31, 32, 43, 44}
    for key, e in arms.items():
        arm = e.get("arm")
        if arm in ("kernel", "kernel_same_device") and smoke.get(int(key), 0) == 0 \
                and int(key) not in SOFTMAX_ONLY:
            e["arm"] = arm.replace("kernel", "port")
            e["note"] = ("no custom kernel executed at runtime: activations are inline F.* or "
                         "library-internal (LSTM/GRU/Mamba2/plain conv)")
    counts = {}
    for e in arms.values():
        counts[e.get("arm")] = counts.get(e.get("arm"), 0) + 1
    out = {"schema": "kb_musa_l3_arms/1.0.0",
           "note": "kernel = full-model port with activation/BN MUSA kernels; library = full-model library baseline",
           "counts": counts, "problems": arms}
    path = os.path.join(REPO, "level3", "arms.json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    print(json.dumps(counts, ensure_ascii=False))


if __name__ == "__main__":
    main()
