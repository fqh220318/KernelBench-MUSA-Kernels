#!/usr/bin/env python3
"""Build the formal release control plane for KernelBench-MUSA-Kernels.

Outputs (deterministic, strict JSON, no NaN/Infinity):
  MANIFEST.json                    all published objects (302 files) + release tooling
  release/selected_candidates.json task -> selected object, arm, sha256
  verification/matrix.json         one cell per (task/arm, seed, transform, reference)
  verification/status.json         derived counts + per-cell status (no latest-wins)

Usage:
  python3 tools/build_manifest.py --root . \
      --evidence /root/MUSA_Operator_Eval_Private/evidence/kb_musa_v2 \
      --audit-evidence /root/MUSA_Operator_Eval_Private/evidence/kb_musa_audit
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os

SPEC_REL = "release/release_spec.json"
SCHEMA_MANIFEST = "kb_musa_manifest/2.0.0"
SCHEMA_SELECTED = "kb_musa_selected/1.0.0"
SCHEMA_MATRIX = "kb_musa_matrix/1.0.0"
SCHEMA_STATUS = "kb_musa_status/1.0.0"
RESULT_ENUM = {
    "candidate_correctness_pass", "candidate_correctness_mismatch", "blocked", "unknown",
    "same_device_parity_pass", "same_device_parity_mismatch",
}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def strict_load(path: str):
    def reject(value):
        raise ValueError(f"non-finite JSON constant {value!r} in {path}")

    with open(path, encoding="utf-8") as fh:
        return json.load(fh, parse_constant=reject)


def atomic_write(path: str, payload: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1, sort_keys=False)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def finite_or_none(v):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f and f not in (float("inf"), float("-inf")) else None


def classify_group(rel: str) -> tuple[str, int, int]:
    if rel.startswith("level1/"):
        return "primary_candidate", 1, int(rel.split("/")[1].split("_")[1])
    if rel.startswith("level2/"):
        return "primary_candidate", 2, int(rel.split("/")[1].split("_")[1])
    if rel.startswith("level3/"):
        return "primary_candidate", 3, int(rel.split("/")[1].split("_")[1])
    if rel.startswith("solutions/level1/"):
        return "repair_candidate", 1, int(rel.split("/")[2].split("_")[1])
    if rel.startswith("solutions/l3_library/"):
        return "library_baseline", 3, int(rel.split("/")[2].split("_")[1])
    raise ValueError(f"unexpected object path {rel}")


def load_evidence(evidence_dir: str, audit_dir: str) -> list[dict]:
    records = []
    for base in (evidence_dir, audit_dir):
        if not base or not os.path.isdir(base):
            continue
        for path in glob.glob(os.path.join(base, "**", "*.json"), recursive=True):
            name = os.path.basename(path)
            if not (name.startswith("l") and ("_cand_" in name or "_same_device_" in name)):
                continue
            try:
                # historical evidence may carry Infinity in tolerance; parse leniently here,
                # the validator decides how to report non-finite legacy fields
                with open(path, encoding="utf-8") as fh:
                    d = json.load(fh)
            except Exception:  # noqa: BLE001 - unreadable evidence is surfaced by the validator
                continue
            if not isinstance(d, dict):
                continue
            d["_path"] = path
            records.append(d)
    return records


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--evidence", default=os.environ.get("KB_MUSA_EVIDENCE",
                                                         "/root/MUSA_Operator_Eval_Private/evidence/kb_musa_v2"))
    ap.add_argument("--audit-evidence", default=os.environ.get("KB_MUSA_AUDIT_EVIDENCE",
                                                               "/root/MUSA_Operator_Eval_Private/evidence/kb_musa_audit"))
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    spec = strict_load(os.path.join(root, SPEC_REL))
    allowed_devices = set(spec.get("environment", {}).get("device_instance_ids", []))
    allowed_snapshots = set(spec.get("environment", {}).get("snapshot_ids", []))
    runner_sha = sha256(os.path.join(root, "tools", "verify_candidate.py"))
    records = load_evidence(args.evidence, args.audit_evidence)

    # ---- objects (all 302 candidate/baseline files) ----
    paths = []
    for group in ("level1", "level2", "level3", "solutions/level1", "solutions/l3_library"):
        paths += sorted(glob.glob(os.path.join(root, group, "problem_*", "model_new.py")))
    objects = []
    by_key = {}
    for p in paths:
        rel = os.path.relpath(p, root).replace(os.sep, "/")
        otype, level, pid = classify_group(rel)
        entry = {"path": rel, "object_type": otype, "level": level, "problem_id": pid,
                 "sha256": sha256(p)}
        objects.append(entry)
        by_key[(level, pid, rel)] = entry
    counts = {t: sum(1 for o in objects if o["object_type"] == t) for t in
              ("primary_candidate", "repair_candidate", "library_baseline")}
    assert counts["primary_candidate"] == 250, counts
    assert counts["repair_candidate"] == 2, counts
    assert counts["library_baseline"] == 50, counts

    # ---- selected candidates (one per task, library baselines separate) ----
    selected = []
    for level in (1, 2, 3):
        for pid in range(1, 101 if level < 3 else 51):
            repair = by_key.get((level, pid, f"solutions/level1/problem_{pid:03d}/model_new.py"))
            if level == 1 and repair:
                chosen = repair
            else:
                chosen = by_key[(level, pid, f"level{level}/problem_{pid:03d}/model_new.py")]
            selected.append({"level": level, "problem_id": pid, "arm": "repair" if chosen["object_type"] == "repair_candidate" else "primary",
                             "path": chosen["path"], "sha256": chosen["sha256"]})
    library = [{"level": 3, "problem_id": o["problem_id"], "arm": "library",
                "path": o["path"], "sha256": o["sha256"]}
               for o in objects if o["object_type"] == "library_baseline"]
    selected_payload = {"schema": SCHEMA_SELECTED, "release": spec["release"],
                        "tasks": 250, "library_baselines": 50, "selected": selected, "library": library}
    atomic_write(os.path.join(root, "release", "selected_candidates.json"), selected_payload)

    # ---- matrix ----
    def find_standard(level, pid, sha, seed, transform):
        def tf(r):
            return r.get("input_transform") or "none"
        hits = [r for r in records if r.get("kind") != "same_device_parity"
                and r.get("candidate_sha256") == sha and r.get("level") == level
                and r.get("problem_id") == pid and r.get("seed") == seed
                and tf(r) == transform and r.get("result") in RESULT_ENUM]
        if not hits:
            return None
        hits.sort(key=lambda r: (r.get("finished_at") or "", r.get("_path") or ""))
        return hits[-1]

    def find_same_device(pid, library_arm):
        def hit(r):
            if r.get("kind") != "same_device_parity" or r.get("level") != 3 or r.get("problem_id") != pid:
                return False
            path = r.get("_path") or ""
            return ("l3_library" in path) if library_arm else ("l3_library" not in path)
        hits = [r for r in records if hit(r)]
        primary = [r for r in hits if r.get("seed") == 0]
        pool = primary or hits
        return pool[-1] if pool else None

    cells = []
    def add_cell(sel, seed, transform, reference, result, rec, note=""):
        dtype_match = (rec or {}).get("dtype_match")
        if result == "candidate_correctness_pass" and dtype_match is False:
            result = "blocked"  # dtype mismatch is a gate, never a pass
        status = result if result else "missing"
        cells.append({
            "cell_id": f"L{sel['level']}-P{sel['problem_id']:03d}-{sel['arm']}-s{seed}-{transform}-{reference}",
            "level": sel["level"], "problem_id": sel["problem_id"], "arm": sel["arm"],
            "candidate_path": sel["path"], "candidate_sha256": sel["sha256"],
            "seed": seed, "input_transform": transform, "reference": reference,
            "status": status,
            "runner_sha256": (rec or {}).get("runner_sha256"),
            "runner_current": bool(rec and rec.get("runner_sha256") == runner_sha),
            "device_instance_id": (rec or {}).get("device_instance_id"),
            "snapshot_id": (rec or {}).get("snapshot_id"),
            "max_abs_diff": finite_or_none((rec or {}).get("max_abs_diff")),
            "dtype_match": (rec or {}).get("dtype_match"),
            "evidence_path": (rec or {}).get("_path"),
            "run_id": (rec or {}).get("run_id"),
            "note": note,
        })

    for sel in selected:
        for seed in (0, 1):
            rec = find_standard(sel["level"], sel["problem_id"], sel["sha256"], seed, "none")
            result = (rec or {}).get("result") if rec else None
            if rec and rec.get("runner_sha256") != runner_sha:
                result = "legacy_unreproducible"
            if rec and (rec.get("device_instance_id") not in allowed_devices
                        or rec.get("snapshot_id") not in allowed_snapshots):
                result = "blocked"
            add_cell(sel, seed, "none", "cpu_fp32", result, rec)
    # library baseline cells (seed 0, cpu reference)
    for lib in library:
        rec = find_standard(3, lib["problem_id"], lib["sha256"], 0, "none")
        result = (rec or {}).get("result") if rec else None
        if rec and rec.get("runner_sha256") != runner_sha:
            result = "legacy_unreproducible"
        if rec and (rec.get("device_instance_id") not in allowed_devices
                    or rec.get("snapshot_id") not in allowed_snapshots):
            result = "blocked"
        add_cell(lib, 0, "none", "cpu_fp32", result, rec)

    # L3 48/49 same-device parity cells (both arms)
    for pid in (48, 49):
        for sel in [s for s in selected if s["level"] == 3 and s["problem_id"] == pid]:
            rec = find_same_device(pid, sel["arm"] == "library")
            add_cell(sel, 0, "none", "musa_upstream_parity",
                     (rec or {}).get("result") if rec else None, rec,
                     "parity_only: not counted as cpu-reference pass" if rec else "missing same-device evidence")
        for lib in [l for l in library if l["problem_id"] == pid]:
            rec = find_same_device(pid, True)
            add_cell(lib, 0, "none", "musa_upstream_parity",
                     (rec or {}).get("result") if rec else None, rec,
                     "parity_only: not counted as cpu-reference pass" if rec else "missing same-device evidence")

    matrix = {"schema": SCHEMA_MATRIX, "release": spec["release"], "protocol_version": spec["protocol"]["version"],
              "runner_sha256": runner_sha, "cells": cells}
    atomic_write(os.path.join(root, "verification", "matrix.json"), matrix)

    # ---- status ----
    summary = {}
    for c in cells:
        summary[c["status"]] = summary.get(c["status"], 0) + 1
    status = {
        "schema": SCHEMA_STATUS,
        "release": spec["release"],
        "protocol_version": spec["protocol"]["version"],
        "runner_sha256": runner_sha,
        "counts": {
            "cells": len(cells),
            "tasks": len(selected),
            "library_baselines": len(library),
            "candidate_files": len(objects),
            "candidate_correctness_pass": summary.get("candidate_correctness_pass", 0),
            "candidate_correctness_mismatch": summary.get("candidate_correctness_mismatch", 0),
            "blocked": summary.get("blocked", 0),
            "unknown": summary.get("unknown", 0),
            "legacy_unreproducible": summary.get("legacy_unreproducible", 0),
            "missing": summary.get("missing", 0),
            "same_device_parity_pass": summary.get("same_device_parity_pass", 0),
            "same_device_parity_mismatch": summary.get("same_device_parity_mismatch", 0),
        },
        "by_cell": [{k: c[k] for k in ("cell_id", "level", "problem_id", "arm", "seed",
                                       "input_transform", "reference", "status", "runner_current",
                                       "device_instance_id", "snapshot_id", "max_abs_diff", "evidence_path")}
                    for c in cells],
    }
    atomic_write(os.path.join(root, "verification", "status.json"), status)

    # ---- manifest (all 302 objects + release control files) ----
    control = [SPEC_REL, "release/selected_candidates.json", "release/provenance.json",
               "verification/matrix.json", "verification/status.json",
               "schemas/candidate_evidence.schema.json", "schemas/release_status.schema.json",
               "tools/verify_candidate.py", "tools/run_verify.py", "tools/build_manifest.py",
               "tools/gen_provenance.py", "tools/validate_release.py", "tools/kb_ops_lib.py",
               "tools/gen_l2_ops.py", "tools/gen_l3.py", "tools/numeric_report.py",
               "tools/audit_products.py", "tools/runtime_kernel_coverage.py",
               "tools/gen_evidence_index.py", "tools/update_arms_from_coverage.py",
               "tools/same_device_check.py", "tests/test_validate_release.py"]
    tools = [{"path": rel, "sha256": sha256(os.path.join(root, rel))} for rel in control
             if os.path.isfile(os.path.join(root, rel))]
    manifest = {
        "schema": SCHEMA_MANIFEST,
        "release": spec["release"],
        "objects": objects,
        "control": tools,
        "counts": {"objects": len(objects), "control": len(tools),
                   "primary_candidate": counts["primary_candidate"],
                   "repair_candidate": counts["repair_candidate"],
                   "library_baseline": counts["library_baseline"],
                   "tasks": 250, "candidate_files": len(objects)},
    }
    atomic_write(os.path.join(root, "MANIFEST.json"), manifest)
    print(json.dumps({"objects": len(objects), "cells": len(cells), "status": status["counts"]},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
