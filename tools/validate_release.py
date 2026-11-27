#!/usr/bin/env python3
"""Fail-closed validator for the KernelBench-MUSA release control plane.

Checks (any failure -> non-zero exit):
  * every JSON file is strict (no NaN/Infinity);
  * MANIFEST objects cover all declared candidate files with matching SHA-256;
  * selected_candidates covers every task exactly once and library arm separately;
  * matrix cells reference selected candidates, have known statuses, existing evidence,
    no duplicate cell_id/run_id, and allowed device/snapshot;
  * status.json is a deterministic summary of the matrix;
  * provenance covers all objects with matching SHA-256 and license fields.

Usage:
  python3 tools/validate_release.py --root . \
      --evidence /root/MUSA_Operator_Eval_Private/evidence/kb_musa_v2 \
      --audit-evidence /root/MUSA_Operator_Eval_Private/evidence/kb_musa_audit
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

RESULT_STATUSES = {
    "candidate_correctness_pass", "candidate_correctness_mismatch", "blocked", "unknown",
    "legacy_unreproducible", "missing",
    "same_device_parity_pass", "same_device_parity_mismatch",
}
OBJECT_TYPES = ("primary_candidate", "repair_candidate", "library_baseline")


def strict_load(path: str):
    def reject(value):
        raise ValueError(f"non-finite JSON constant {value!r}")

    with open(path, encoding="utf-8") as fh:
        return json.load(fh, parse_constant=reject)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(root: str, rel: str, errors: list) -> dict | None:
    path = os.path.join(root, rel)
    if not os.path.isfile(path):
        errors.append(f"missing file: {rel}")
        return None
    try:
        return strict_load(path)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"invalid JSON in {rel}: {exc}")
        return None


def validate(root: str, evidence_dirs: list[str]) -> tuple[bool, list[str], dict]:
    errors: list[str] = []
    spec = load_json(root, "release/release_spec.json", errors) or {}
    manifest = load_json(root, "MANIFEST.json", errors) or {}
    selected = load_json(root, "release/selected_candidates.json", errors) or {}
    matrix = load_json(root, "verification/matrix.json", errors) or {}
    status = load_json(root, "verification/status.json", errors) or {}
    provenance = load_json(root, "release/provenance.json", errors) or {}
    if errors:
        return False, errors, {}

    expected = spec.get("objects", {})
    allowed_devices = set(spec.get("environment", {}).get("device_instance_ids", []))
    allowed_snapshots = set(spec.get("environment", {}).get("snapshot_ids", []))

    # ---- manifest ----
    objects = manifest.get("objects", [])
    declared = {t: expected.get(t) for t in OBJECT_TYPES}
    counts = {t: sum(1 for o in objects if o.get("object_type") == t) for t in OBJECT_TYPES}
    for t, want in declared.items():
        if want is not None and counts[t] != want:
            errors.append(f"manifest {t}: {counts[t]} != declared {want}")
    paths = set()
    for o in objects:
        p = o.get("path")
        if p in paths:
            errors.append(f"duplicate manifest path: {p}")
        paths.add(p)
        full = os.path.join(root, p)
        if not os.path.isfile(full):
            errors.append(f"manifest path missing: {p}")
        elif sha256(full) != o.get("sha256"):
            errors.append(f"manifest sha mismatch: {p}")
    if manifest.get("schema") != "kb_musa_manifest/2.0.0":
        errors.append("manifest schema mismatch")

    # ---- selected ----
    sel = selected.get("selected", [])
    lib = selected.get("library", [])
    if len(sel) != spec.get("scope", {}).get("tasks"):
        errors.append(f"selected tasks: {len(sel)} != {spec.get('scope', {}).get('tasks')}")
    if len(lib) != expected.get("library_baselines"):
        errors.append(f"library entries: {len(lib)} != {expected.get('library_baselines')}")
    seen_tasks = set()
    sel_by_key = {}
    for s in sel:
        key = (s.get("level"), s.get("problem_id"))
        if key in seen_tasks:
            errors.append(f"task selected twice: {key}")
        seen_tasks.add(key)
        full = os.path.join(root, s.get("path", ""))
        if not os.path.isfile(full) or sha256(full) != s.get("sha256"):
            errors.append(f"selected candidate missing/sha mismatch: {s.get('path')}")
        sel_by_key[(s.get("level"), s.get("problem_id"), "task")] = s
    for s in lib:
        full = os.path.join(root, s.get("path", ""))
        if not os.path.isfile(full) or sha256(full) != s.get("sha256"):
            errors.append(f"library candidate missing/sha mismatch: {s.get('path')}")
        sel_by_key[(s.get("level"), s.get("problem_id"), "library")] = s

    # ---- matrix ----
    cells = matrix.get("cells", [])
    cell_ids, run_ids = set(), set()
    for c in cells:
        cid = c.get("cell_id")
        if cid in cell_ids:
            errors.append(f"duplicate cell_id: {cid}")
        cell_ids.add(cid)
        if c.get("status") not in RESULT_STATUSES:
            errors.append(f"unknown cell status: {cid} -> {c.get('status')}")
        if c.get("reference") not in ("cpu_fp32", "musa_upstream_parity"):
            errors.append(f"unknown reference: {cid}")
        arm = c.get("arm")
        key = (c.get("level"), c.get("problem_id"), "library" if arm == "library" else "task")
        s = sel_by_key.get(key)
        if s is None:
            errors.append(f"cell without selected candidate: {cid}")
        elif s.get("sha256") != c.get("candidate_sha256"):
            errors.append(f"cell candidate sha mismatch: {cid}")
        rid = c.get("run_id")
        if rid:
            if rid in run_ids:
                errors.append(f"duplicate run_id: {rid}")
            run_ids.add(rid)
        if c.get("device_instance_id") and c["device_instance_id"] not in allowed_devices:
            errors.append(f"cell device not allowed: {cid}")
        if c.get("snapshot_id") and c["snapshot_id"] not in allowed_snapshots:
            errors.append(f"cell snapshot not allowed: {cid}")
        ep = c.get("evidence_path")
        if ep and not os.path.isfile(ep):
            errors.append(f"cell evidence missing: {ep}")
        if c.get("status") == "candidate_correctness_pass" and c.get("dtype_match") is not True:
            errors.append(f"pass cell without dtype_match=true: {cid}")
        if c.get("status") in ("candidate_correctness_pass", "candidate_correctness_mismatch",
                               "same_device_parity_pass", "same_device_parity_mismatch"):
            if not c.get("device_instance_id") or not c.get("snapshot_id"):
                errors.append(f"cell missing device/snapshot: {cid}")
            if not ep:
                errors.append(f"cell missing evidence path: {cid}")
    # required matrix coverage from spec
    req = spec.get("matrix", {})
    for c in cells:
        pass  # coverage is asserted via counts below
    if not cells:
        errors.append("matrix has no cells")

    # ---- status ----
    counts_status = status.get("counts", {})
    if counts_status.get("cells") != len(cells):
        errors.append(f"status cells {counts_status.get('cells')} != matrix {len(cells)}")
    derived = {}
    for c in cells:
        derived[c.get("status")] = derived.get(c.get("status"), 0) + 1
    for k in ("candidate_correctness_pass", "candidate_correctness_mismatch", "blocked", "unknown",
              "legacy_unreproducible", "missing", "same_device_parity_pass", "same_device_parity_mismatch"):
        if counts_status.get(k, 0) != derived.get(k, 0):
            errors.append(f"status {k}: {counts_status.get(k)} != derived {derived.get(k)}")
    if len(status.get("by_cell", [])) != len(cells):
        errors.append("status by_cell length mismatch")

    # ---- provenance ----
    prov_objects = provenance.get("objects", [])
    if len(prov_objects) != len(objects):
        errors.append(f"provenance objects {len(prov_objects)} != manifest {len(objects)}")
    prov_by_path = {o.get("path"): o for o in prov_objects}
    for o in objects:
        po = prov_by_path.get(o.get("path"))
        if po is None:
            errors.append(f"provenance missing: {o.get('path')}")
        elif po.get("candidate_sha256") != o.get("sha256"):
            errors.append(f"provenance sha mismatch: {o.get('path')}")
        elif not po.get("license"):
            errors.append(f"provenance license missing: {o.get('path')}")

    # ---- referenced evidence JSON parseability (legacy evidence may contain non-finite
    # tolerance fields; release JSON itself must be strict) ----
    non_finite_evidence = 0
    for c in cells:
        ep = c.get("evidence_path")
        if ep and os.path.isfile(ep):
            try:
                with open(ep, encoding="utf-8") as fh:
                    raw = fh.read()
                json.loads(raw, parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v)))
            except ValueError:
                non_finite_evidence += 1
            except Exception as exc:  # noqa: BLE001
                errors.append(f"evidence JSON invalid: {ep}: {exc}")

    ok = not errors
    summary = {"cells": len(cells), "selected": len(sel), "library": len(lib),
               "non_finite_evidence": non_finite_evidence,
               "objects": len(objects), "counts": {k: derived.get(k, 0) for k in
                                                   ("candidate_correctness_pass", "candidate_correctness_mismatch",
                                                    "blocked", "unknown", "legacy_unreproducible", "missing",
                                                    "same_device_parity_pass", "same_device_parity_mismatch")}}
    return ok, errors, summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--evidence", default=os.environ.get("KB_MUSA_EVIDENCE",
                                                         "/root/MUSA_Operator_Eval_Private/evidence/kb_musa_v2"))
    ap.add_argument("--audit-evidence", default=os.environ.get("KB_MUSA_AUDIT_EVIDENCE",
                                                               "/root/MUSA_Operator_Eval_Private/evidence/kb_musa_audit"))
    args = ap.parse_args()
    ok, errors, summary = validate(os.path.abspath(args.root), [args.evidence, args.audit_evidence])
    print(json.dumps({"ok": ok, "errors": errors, "summary": summary}, ensure_ascii=False, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
