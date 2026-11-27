#!/usr/bin/env python3
"""Build MANIFEST.json and verification/status.json for the KB-MUSA kernel repository.

Reads the kernel tree (level1/, level3/, solutions/level1/) and, when available,
the bound evidence records from the private evaluation repository
(``evidence/kb_musa_v2/**/l{level}_cand_*.json``).

This script intentionally keeps the repository self-describing:

* MANIFEST.json  -> every kernel file with sha256/bytes/provenance;
* verification/status.json -> the latest bound candidate-correctness record per
  (group, level, problem_id), including device binding and the evidence path.

It never writes outside ``--root`` and never contacts the network.
"""
from __future__ import annotations

import argparse
import ast
import glob
import hashlib
import json
import os
import time

SCHEMA = "kb_musa_kernels/1.0.0"
VSCHEMA = "kb_musa_kernels_verification/1.0.0"
GROUPS = (("level1", 1, "legacy_reference_deepseek_api"),
          ("level2", 2, "kb_l2_port_library"),
          ("level3", 3, "legacy_reference_deepseek_api"),
          ("solutions/level1", 1, "kb_solution"),
          ("solutions/level2_fused", 2, "kb_l2_port_fused"),
          ("solutions/level3", 3, "kb_solution"))


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write(path: str, payload: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1, sort_keys=False)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def classify_implementation(path: str) -> str:
    """Heuristic implementation kind: musa_extension / library_dispatch / torch_composition."""
    try:
        with open(path, encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
    except Exception:  # noqa: BLE001
        return "unknown"
    ext_names = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            value = node.value
            if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "load_inline":
                ext_names.add(node.targets[0].id)
    model_new = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ModelNew"), None)
    if model_new is None:
        return "unknown"
    ext_used, library = False, False
    for item in model_new.body:
        if not isinstance(item, ast.FunctionDef):
            continue
        for node in ast.walk(item):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Attribute):
                target = node.targets[0]
                if isinstance(target.value, ast.Name) and target.value.id == "self":
                    value = node.value
                    if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) \
                            and isinstance(value.func.value, ast.Name) and value.func.value.id == "nn":
                        library = True
                    if isinstance(value, ast.Name) and value.id in ext_names:
                        ext_used = True
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                func = node.func
                if isinstance(func.value, ast.Name) and func.value.id in ext_names:
                    ext_used = True
                if isinstance(func.value, ast.Attribute) and isinstance(func.value.value, ast.Name) \
                        and func.value.value.id == "self" and func.value.attr in ext_names:
                    ext_used = True
    if not ext_used:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                    and isinstance(node.func.value, ast.Name) and node.func.value.id in ext_names:
                ext_used = True
                break
    if ext_used and library:
        return "hybrid_kernel_library"
    if library:
        return "library_dispatch"
    if ext_used:
        return "musa_extension"
    return "torch_composition"


def collect_kernels(root: str) -> list[dict]:
    arms = {}
    arms_path = os.path.join(root, "level2", "arms.json")
    if os.path.isfile(arms_path):
        try:
            arms = json.load(open(arms_path, encoding="utf-8")).get("problems", {})
        except Exception:  # noqa: BLE001
            arms = {}
    arms3 = {}
    arms3_path = os.path.join(root, "level3", "arms.json")
    if os.path.isfile(arms3_path):
        try:
            arms3 = json.load(open(arms3_path, encoding="utf-8")).get("problems", {})
        except Exception:  # noqa: BLE001
            arms3 = {}
    kernels = []
    for group, level, provenance in GROUPS:
        for path in sorted(glob.glob(os.path.join(root, group, "problem_*", "model_new.py"))):
            rel = os.path.relpath(path, root).replace(os.sep, "/")
            pid = int(os.path.basename(os.path.dirname(path)).split("_")[1])
            text = open(path, encoding="utf-8").read()
            prov = provenance
            l2_arm = None
            l3_arm = None
            if group == "level2":
                l2_arm = (arms.get(str(pid)) or {}).get("arm")
                if l2_arm and l2_arm != "missing":
                    prov = f"kb_l2_port_{l2_arm}"
            if group == "level3":
                l3_arm = (arms3.get(str(pid)) or {}).get("arm")
                if l3_arm and l3_arm != "missing":
                    prov = f"kb_l3_port_{l3_arm}"
            kernels.append({
                "group": group,
                "level": level,
                "problem_id": pid,
                "path": rel,
                "sha256": sha256_file(path),
                "bytes": os.path.getsize(path),
                "implementation_kind": classify_implementation(path),
                "provenance": prov,
                **({"l2_arm": l2_arm} if group == "level2" else {}),
                **({"l3_arm": l3_arm} if group == "level3" else {}),
            })
    kernels.sort(key=lambda k: (k["level"], k["problem_id"], k["group"]))
    return kernels


def collect_verification(evidence_root: str, audit_root: str = "") -> list[dict]:
    records = []
    if not evidence_root or not os.path.isdir(evidence_root):
        return records
    for path in sorted(glob.glob(os.path.join(evidence_root, "**", "l*_cand_*.json"), recursive=True)):
        if os.path.basename(path).startswith("index_"):
            continue
        try:
            d = json.load(open(path, encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        group = "solutions" if os.sep + "solutions" + os.sep in path else "legacy_reference"
        records.append({
            "group": group,
            "level": d.get("level"),
            "problem_id": d.get("problem_id"),
            "result": d.get("result"),
            "max_abs_diff": d.get("max_abs_diff"),
            "allclose": d.get("allclose"),
            "candidate_sha256": d.get("candidate_sha256"),
            "problem_sha256": d.get("problem_sha256"),
            "device_name": d.get("device_name"),
            "device_instance_id": d.get("device_instance_id"),
            "snapshot_id": d.get("snapshot_id"),
            "python": d.get("python"),
            "torch": d.get("torch"),
            "torch_musa": d.get("torch_musa"),
            "seed": d.get("seed"),
            "tolerance": d.get("tolerance"),
            "started_at": d.get("started_at"),
            "finished_at": d.get("finished_at"),
            "evidence_path": os.path.relpath(path, evidence_root).replace(os.sep, "/"),
        })
    if audit_root and os.path.isdir(audit_root):
        for path in sorted(glob.glob(os.path.join(audit_root, "**", "*_same_device_*.json"), recursive=True)):
            try:
                d = json.load(open(path, encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            mtime = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(os.path.getmtime(path)))
            records.append({
                "group": "audit_same_device",
                "level": d.get("level", 3),
                "problem_id": d.get("problem_id"),
                "result": d.get("result"),
                "max_abs_diff": d.get("max_abs_diff"),
                "allclose": d.get("allclose"),
                "candidate_sha256": None,
                "problem_sha256": None,
                "device_name": d.get("device"),
                "device_instance_id": d.get("device_instance_id"),
                "snapshot_id": d.get("snapshot"),
                "python": None,
                "torch": None,
                "torch_musa": None,
                "seed": d.get("seed"),
                "tolerance": d.get("tolerance"),
                "started_at": None,
                "finished_at": mtime,
                "evidence_path": os.path.relpath(path, audit_root).replace(os.sep, "/"),
            })
    # keep every record; callers derive the per-slot latest view
    records.sort(key=lambda r: (r.get("level") or 0, r.get("problem_id") or 0,
                                r.get("finished_at") or "", r.get("evidence_path") or ""))
    return records


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--evidence", default=os.environ.get("KB_MUSA_EVIDENCE",
                                                         "/root/MUSA_Operator_Eval_Private/evidence/kb_musa_v2"),
                    help="private evidence root (kb_musa_v2); omit to skip verification")
    ap.add_argument("--audit-evidence", default=os.environ.get("KB_MUSA_AUDIT_EVIDENCE",
                                                               "/root/MUSA_Operator_Eval_Private/evidence/kb_musa_audit"),
                    help="private audit evidence root (same-device parity records)")
    args = ap.parse_args()
    root = os.path.abspath(args.root)

    kernels = collect_kernels(root)
    audit_evidence = args.audit_evidence
    verification = collect_verification(args.evidence, audit_evidence)
    manifest = {
        "schema": SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "note": ("Kernel candidates only; upstream KernelBench problem files are NOT redistributed here. "
                 "Candidate-correctness pass does not imply ported_verified."),
        "counts": {
            "kernels": len(kernels),
            "by_group": {g: sum(1 for k in kernels if k["group"] == g) for g in sorted({k["group"] for k in kernels})},
        },
        "kernels": kernels,
    }
    atomic_write(os.path.join(root, "MANIFEST.json"), manifest)

    os.makedirs(os.path.join(root, "verification"), exist_ok=True)
    latest: dict[tuple, dict] = {}
    for r in verification:
        key = (r.get("level"), r.get("problem_id"))
        stamp = (r.get("finished_at") or "", r.get("evidence_path") or "")
        prev = latest.get(key)
        if prev is None or stamp > ((prev.get("finished_at") or ""), (prev.get("evidence_path") or "")):
            latest[key] = r
    slots = [latest[k] for k in sorted(latest, key=lambda x: (x[0] or 0, x[1] or 0))]
    status = {
        "schema": VSCHEMA,
        "generated_at": manifest["generated_at"],
        "evidence_root": "private evaluation repo: evidence/kb_musa_v2 (not duplicated here)",
        "note": ("Snapshot of bound candidate-correctness records. Authoritative evidence lives in the "
                 "private evaluation repository; this file is a derived index. 'by_slot' is the latest "
                 "record per (level, problem_id); 'records' keeps every observed record."),
        "counts": {
            "records": len(verification),
            "slots": len(slots),
            "pass": sum(1 for r in slots if r["result"] == "candidate_correctness_pass"),
            "same_device_pass": sum(1 for r in slots if r["result"] == "same_device_parity_pass"),
        },
        "by_slot": slots,
        "records": verification,
    }
    atomic_write(os.path.join(root, "verification", "status.json"), status)

    print(json.dumps({"kernels": len(kernels), "verification": len(verification),
                      "pass": status["counts"]["pass"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
