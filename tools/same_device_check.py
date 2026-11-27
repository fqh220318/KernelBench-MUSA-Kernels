#!/usr/bin/env python3
"""Same-device parity check for numerically unstable L3 models (Mamba2 48/49).

Records full binding: candidate/problem/runner SHA-256, device_instance_id,
snapshot_id, environment, seed, tolerance, timings and run_id.

Usage:
  python3 tools/same_device_check.py --candidate-root <dir> --ids 48,49 \
      --out <evidence dir> --snapshot musa-5f9d7b9dd1233a68
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
import time
import uuid

import torch

sys.path.insert(0, "/root/MUSA_Operator_Compliance/src")
import torchada  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER = os.path.join(HERE, "verify_candidate.py")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def device_instance_id() -> str | None:
    try:
        out = subprocess.run(["mthreads-gmi", "-q"], capture_output=True, text=True, timeout=30).stdout
    except Exception:  # noqa: BLE001
        return None
    m = re.search(r"GPU UUID\s*:\s*(\S+)", out)
    return "gpu-" + hashlib.sha256(m.group(1).encode()).hexdigest()[:16] if m else None


def device_name() -> str:
    try:
        out = subprocess.run(["mthreads-gmi"], capture_output=True, text=True, timeout=30).stdout
        m = re.search(r"(MTT\s+S\d+\w*)", out)
        return m.group(1) if m else "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def load(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def find(pid: int, root: str) -> str | None:
    for f in os.listdir(root):
        if f.startswith(f"{pid}_") and f.endswith(".py"):
            return os.path.join(root, f)
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate-root", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--upstream-root", default="/root/MUSA_Operator_Compliance/KernelBench/level3")
    ap.add_argument("--snapshot", default="musa-5f9d7b9dd1233a68")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cand_root = os.path.abspath(args.candidate_root)
    os.makedirs(args.out, exist_ok=True)
    tag = "l3" if "l3_library" not in cand_root else "l3_library"
    runner_sha = sha256_file(RUNNER) if os.path.isfile(RUNNER) else None
    dev_id = device_instance_id()
    dev_name = device_name()
    for pid in [int(x) for x in args.ids.split(",")]:
        problem = find(pid, args.upstream_root)
        cand = os.path.join(cand_root, f"problem_{pid:03d}", "model_new.py")
        ref_mod = load(problem, f"ref{pid}")
        cand_mod = load(cand, f"cand{tag}{pid}")
        torch.manual_seed(args.seed)
        init = ref_mod.get_init_inputs()
        ref = ref_mod.Model(*init).eval().to("musa")
        torch.manual_seed(args.seed)
        candidate = cand_mod.ModelNew(*init).eval().to("musa")
        torch.manual_seed(args.seed)
        inputs = [t.to("musa") for t in ref_mod.get_inputs()]
        started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        with torch.no_grad():
            r = ref(*inputs)
            c = candidate(*inputs)
            torch.musa.synchronize()
        finished = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        d = (r - c).abs()
        ok = bool(torch.allclose(r, c, atol=1e-2, rtol=1e-2))
        rec = {
            "schema": "kb_musa_l3_same_device/1.1.0",
            "level": 3,
            "problem_id": pid,
            "kind": "same_device_parity",
            "result": "same_device_parity_pass" if ok else "same_device_parity_mismatch",
            "run_id": uuid.uuid4().hex,
            "reference": "musa_upstream",
            "candidate_path": os.path.abspath(cand),
            "candidate_sha256": sha256_file(cand),
            "problem_file": os.path.basename(problem),
            "problem_sha256": sha256_file(problem),
            "runner_sha256": runner_sha,
            "device": "musa",
            "device_name": dev_name,
            "device_instance_id": dev_id,
            "snapshot_id": args.snapshot,
            "hostname": platform.node(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_musa": getattr(torch, "musa", None) and getattr(torch.musa, "__version__", None) or "unknown",
            "seed": args.seed,
            "tolerance": {"atol": 1e-2, "rtol": 1e-2},
            "max_abs_diff": float(d.max()) if torch.isfinite(d.max()) else None,
            "allclose": ok,
            "started_at": started,
            "finished_at": finished,
            "note": ("model outputs ~1e20; CPU-vs-MUSA comparison is not meaningful "
                     "(chaotic amplification); parity_only, not counted as candidate_correctness_pass"),
        }
        suffix = "" if args.seed == 0 else f"_s{args.seed}"
        path = os.path.join(args.out, f"l3_same_device_{tag}_{pid:03d}{suffix}.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(rec, fh, ensure_ascii=False, indent=1)
            fh.write("\n")
        print(pid, tag, rec["result"], rec["max_abs_diff"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
