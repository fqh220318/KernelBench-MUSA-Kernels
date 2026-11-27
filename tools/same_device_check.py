"""Same-device parity check for numerically unstable L3 models (Mamba2).

KernelBench-style: reference Model and candidate ModelNew both execute on the target
device; comparison is meaningful only on the same device because the model is chaotic
(outputs ~1e20; tiny device-op differences amplify).
"""
import importlib.util
import json
import os
import sys

import torch

sys.path.insert(0, "/root/MUSA_Operator_Compliance/src")
import torchada  # noqa: F401
def set_seed(seed):
    torch.manual_seed(seed)
    torch.musa.manual_seed(seed)

LEVEL3 = "/root/MUSA_Operator_Compliance/KernelBench/level3"
CAND = os.environ.get("L3_CAND", "/root/MUSA_Operator_Compliance/KernelBench/musa/solutions/l3")
OUT = "/root/MUSA_Operator_Eval_Private/evidence/kb_musa_audit/l3_same_device"
DEVICE = "musa"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def find(pid, root, prefix=""):
    for f in os.listdir(root):
        if f.startswith(f"{pid}_") and f.endswith(".py"):
            return os.path.join(root, f)
    return None


def main():
    os.makedirs(OUT, exist_ok=True)
    ids = [int(x) for x in sys.argv[1].split(",")]
    for pid in ids:
        ref_mod = load(find(pid, LEVEL3), f"ref{pid}")
        cand_mod = load(os.path.join(CAND, f"problem_{pid:03d}", "model_new.py"), f"cand{pid}")
        set_seed(0)
        init = ref_mod.get_init_inputs()
        ref = ref_mod.Model(*init).eval().to(DEVICE)
        set_seed(0)
        cand = cand_mod.ModelNew(*init).eval().to(DEVICE)
        set_seed(0)
        inp = ref_mod.get_inputs()
        x = [t.to(DEVICE) for t in inp]
        with torch.no_grad():
            r = ref(*x)
            c = cand(*x)
        d = (r - c).abs()
        ok = bool(torch.allclose(r, c, atol=1e-2, rtol=1e-2))
        rec = {
            "schema": "kb_musa_l3_same_device/1.0.0",
            "level": 3,
            "problem_id": pid,
            "kind": "same_device_parity",
            "result": "same_device_parity_pass" if ok else "same_device_parity_mismatch",
            "reference": "upstream Model on musa",
            "candidate": os.path.relpath(CAND, "/root/MUSA_Operator_Compliance") + " ModelNew on musa",
            "device": DEVICE,
            "snapshot": "musa-5f9d7b9dd1233a68",
            "seed": 0,
            "tolerance": {"atol": 1e-2, "rtol": 1e-2},
            "max_abs_diff": float(d.max()),
            "allclose": ok,
            "note": "model outputs ~1e20; CPU-vs-MUSA comparison not meaningful (chaotic amplification)",
        }
        tag = os.path.basename(CAND.rstrip("/"))
        path = os.path.join(OUT, f"l3_same_device_{tag}_{pid:03d}.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(rec, fh, ensure_ascii=False, indent=1)
        print(pid, rec["result"], rec["max_abs_diff"])


if __name__ == "__main__":
    main()
