#!/usr/bin/env python3
"""Build the KB-MUSA v2 release control plane from an explicit evidence selection.

No latest-wins: every required cell is satisfied only by the run_id listed in the
evidence selection table. Incomplete builds write *_partial files and exit non-zero.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import strictjson  # noqa: E402
from cellid import cell_id, expand_cells  # noqa: E402

SCHEMA_MANIFEST = "kb_musa_manifest/2.0.0"
SCHEMA_SELECTED = "kb_musa_selected/2.0.0"
SCHEMA_MATRIX = "kb_musa_matrix/2.0.0"
SCHEMA_STATUS = "kb_musa_status/2.0.0"
GROUPS = ["level1", "level2", "level3", "solutions/level1", "solutions/l3_library"]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def object_type_of(group: str) -> str:
    return {"level1": "primary_candidate", "level2": "primary_candidate",
            "level3": "primary_candidate", "solutions/level1": "repair_candidate",
            "solutions/l3_library": "library_baseline"}[group]


def collect_objects(root: str) -> list[dict]:
    rows = []
    for group in GROUPS:
        for path in sorted(glob.glob(os.path.join(root, group, "problem_*", "model_new.py"))):
            rel = os.path.relpath(path, root).replace(os.sep, "/")
            pid = int(os.path.basename(os.path.dirname(path)).split("_")[1])
            level = {"level1": 1, "level2": 2, "level3": 3, "solutions/level1": 1,
                     "solutions/l3_library": 3}[group]
            rows.append({"path": rel, "object_type": object_type_of(group), "level": level,
                         "problem_id": pid, "sha256": sha256_file(path)})
    return rows


def load_selection(path: str) -> tuple[dict, list[str]]:
    errors = []
    if not os.path.isfile(path):
        return {"cells": []}, [f"missing selection file: {path}"]
    try:
        data = strictjson.load(path)
    except Exception as exc:  # noqa: BLE001
        return {"cells": []}, [f"invalid selection JSON: {exc}"]
    entries = data.get("cells", [])
    by_cell = {}
    for e in entries:
        cid = e.get("cell_id")
        if cid in by_cell:
            errors.append(f"duplicate selection cell: {cid}")
        by_cell[cid] = e
    return {"cells": entries, "by_cell": by_cell}, errors


def derive_cell(cell: dict, entry: dict, evidence_root: str, root: str, spec: dict,
                identity: dict, contract_sha: str, runner_sha: str,
                selected_by_key: dict, problem_hashes: dict, errors: list) -> dict:
    base = dict(cell)
    base.update({"run_id": None, "status": "missing", "result": None, "dtype_match": None,
                 "shape_match": None, "max_abs_diff": None, "relative_error": None,
                 "runner_sha256": None, "contract_sha256": None, "device_instance_id": None,
                 "snapshot_id": None, "record_path": None, "problem_file": None,
                 "problem_sha256": None})
    if entry is None:
        return base
    record_rel = entry.get("record_path")
    record_path = os.path.join(evidence_root, record_rel) if record_rel else None
    if record_path is None or not os.path.isfile(record_path):
        errors.append(f"missing record for {cell['cell_id']}: {record_rel}")
        return base
    if entry.get("record_sha256") != sha256_file(record_path):
        errors.append(f"record sha mismatch for {cell['cell_id']}")
        return base
    try:
        rec = strictjson.load(record_path)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"invalid record for {cell['cell_id']}: {exc}")
        return base
    base.update({"run_id": rec.get("run_id"), "record_path": record_rel,
                 "problem_file": rec.get("problem_file"),
                 "problem_sha256": rec.get("problem_sha256"),
                 "runner_sha256": rec.get("runner_sha256"),
                 "contract_sha256": rec.get("contract_sha256"),
                 "device_instance_id": rec.get("device_instance_id"),
                 "snapshot_id": rec.get("snapshot_id"),
                 "dtype_match": rec.get("dtype_match"),
                 "shape_match": rec.get("shape_match"),
                 "max_abs_diff": rec.get("max_abs_diff"),
                 "relative_error": rec.get("relative_error")})
    status = rec.get("result")
    if status not in {"candidate_correctness_pass", "candidate_correctness_mismatch",
                      "same_device_parity_pass", "same_device_parity_mismatch",
                      "blocked", "unknown", "timeout"}:
        errors.append(f"unknown record result for {cell['cell_id']}: {status!r}")
        base["status"] = "blocked"
        return base
    if rec.get("protocol_version") != spec["protocol_version"]:
        errors.append(f"protocol mismatch for {cell['cell_id']}")
        status = "blocked"
    if rec.get("runner_sha256") != runner_sha:
        errors.append(f"runner mismatch for {cell['cell_id']}")
        status = "blocked"
    if rec.get("contract_sha256") != contract_sha:
        errors.append(f"contract mismatch for {cell['cell_id']}")
        status = "blocked"
    if rec.get("candidate_sha256") != cell["candidate_sha256"]:
        errors.append(f"candidate sha mismatch for {cell['cell_id']}")
        status = "blocked"
    expected_problem = problem_hashes["problems"].get(f"{cell['level']}/{cell['problem_id']}")
    if expected_problem is None or rec.get("problem_sha256") != expected_problem["sha256"]:
        errors.append(f"problem sha mismatch for {cell['cell_id']}")
        status = "blocked"
    if rec.get("device_instance_id") != identity["device_instance_id"]:
        errors.append(f"device mismatch for {cell['cell_id']}")
        status = "blocked"
    if rec.get("snapshot_id") != identity["snapshot_id"]:
        errors.append(f"snapshot mismatch for {cell['cell_id']}")
        status = "blocked"
    if status.endswith("_pass") and (rec.get("dtype_match") is not True or rec.get("shape_match") is not True):
        errors.append(f"pass without dtype/shape match for {cell['cell_id']}")
        status = "blocked"
    base["status"] = status
    base["result"] = rec.get("result")
    return base


def build(root: str, evidence_root: str, selection_path: str, identity_path: str) -> tuple[dict, dict, dict, dict, dict, list]:
    spec = strictjson.load(os.path.join(root, "release", "release_spec.json"))
    contract_sha = sha256_file(os.path.join(root, "release", "correctness_contract.json"))
    runner_sha = sha256_file(os.path.join(root, "tools", "verify_candidate.py"))
    selected = strictjson.load(os.path.join(root, "release", "selected_candidates.json"))
    problem_hashes = strictjson.load(os.path.join(root, "release", "problem_hashes.json"))
    identity = strictjson.load(identity_path)
    errors = []
    if identity.get("protocol_version") != spec["protocol_version"]:
        errors.append("identity protocol mismatch")
    cells = expand_cells(spec, selected)
    selection, sel_errors = load_selection(selection_path)
    errors.extend(sel_errors)
    required_ids = {c["cell_id"] for c in cells}
    extra = [cid for cid in selection["by_cell"] if cid not in required_ids]
    if extra:
        errors.append(f"selection has extra cells: {extra[:5]}")
    selected_by_key = {(e["level"], e["problem_id"]): e for e in selected["selected"]}
    for e in selected["library"]:
        selected_by_key[(e["level"], e["problem_id"], "library")] = e
    matrix_cells = []
    for cell in cells:
        entry = selection["by_cell"].get(cell["cell_id"])
        matrix_cells.append(derive_cell(cell, entry, evidence_root, root, spec, identity,
                                        contract_sha, runner_sha, selected_by_key,
                                        problem_hashes, errors))
    counts = {}
    for c in matrix_cells:
        counts[c["status"]] = counts.get(c["status"], 0) + 1
    complete = (len([c for c in matrix_cells if c["status"] != "missing"]) == len(cells)
                and not errors)
    kb_commit = identity["kb_commit"]
    matrix = {"schema": SCHEMA_MATRIX, "release": spec["release"],
              "protocol_version": spec["protocol_version"], "kb_commit": kb_commit,
              "contract_sha256": contract_sha, "runner_sha256": runner_sha,
              "cells": matrix_cells}
    status = {
        "schema": SCHEMA_STATUS, "release": spec["release"],
        "protocol_version": spec["protocol_version"], "kb_commit": kb_commit,
        "counts": {"cells": len(matrix_cells), "tasks": len(selected["selected"]),
                   "library_baselines": len(selected["library"]),
                   "candidate_files": 302,
                   "candidate_correctness_pass": counts.get("candidate_correctness_pass", 0),
                   "candidate_correctness_mismatch": counts.get("candidate_correctness_mismatch", 0),
                   "same_device_parity_pass": counts.get("same_device_parity_pass", 0),
                   "same_device_parity_mismatch": counts.get("same_device_parity_mismatch", 0),
                   "blocked": counts.get("blocked", 0), "unknown": counts.get("unknown", 0),
                   "timeout": counts.get("timeout", 0), "missing": counts.get("missing", 0)},
        "by_cell": [{k: c[k] for k in ("cell_id", "level", "problem_id", "arm", "seed",
                                       "input_transform", "reference", "status", "run_id",
                                       "candidate_sha256", "runner_sha256", "contract_sha256",
                                       "device_instance_id", "snapshot_id", "dtype_match",
                                       "shape_match", "max_abs_diff", "record_path")}
                    for c in matrix_cells],
    }
    objects = collect_objects(root)
    control = ["release/release_spec.json", "release/correctness_contract.json",
               "release/problem_hashes.json",
               "release/release_identity.json", "release/provenance.json",
               "release/approvals/paper_type_20261128.md",
               "release/approvals/parity_reference_20261128.md",
               "schemas/candidate_evidence.schema.json", "schemas/release_spec.schema.json",
               "schemas/selected_candidates.schema.json", "schemas/matrix.schema.json",
               "schemas/status.schema.json", "schemas/evidence_selection.schema.json",
               "schemas/evidence_index.schema.json", "schemas/manifest.schema.json",
               "schemas/release_identity.schema.json", "schemas/problem_hashes.schema.json",
               "schemas/coverage.schema.json",
               "tools/verify_candidate.py", "tools/run_verify.py", "tools/build_manifest.py",
               "tools/validate_release.py", "tools/cellid.py", "tools/strictjson.py",
               "tools/gen_provenance.py", "tools/gen_problem_hashes.py",
               "tools/gen_evidence_index.py", "tools/make_selection.py",
               "tools/env_probe.py", "tools/numeric_report.py", "tools/audit_products.py",
               "tools/runtime_kernel_coverage.py", "tools/same_device_check.py",
               "tools/kb_ops_lib.py", "tools/gen_l2_ops.py", "tools/gen_l3.py",
               "tests/test_control_plane.py", "tests/fixtures.py",
               "tests/test_kb_ops_musa.py", "environment.lock.json",
               "environment.conda-explicit.txt", "environment.pip-freeze.txt",
               "tools/gen_environment_lock.py", "tools/gen_release_docs.py"]
    control_rows = []
    for rel in control:
        path = os.path.join(root, rel)
        if os.path.isfile(path):
            control_rows.append({"path": rel, "sha256": sha256_file(path)})
    manifest = {"schema": SCHEMA_MANIFEST, "release": spec["release"],
                "protocol_version": spec["protocol_version"], "kb_commit": kb_commit,
                "objects": objects, "control": control_rows,
                "counts": {"objects": len(objects), "candidate_files": len(objects),
                           "primary_candidate": sum(1 for o in objects if o["object_type"] == "primary_candidate"),
                           "repair_candidate": sum(1 for o in objects if o["object_type"] == "repair_candidate"),
                           "library_baseline": sum(1 for o in objects if o["object_type"] == "library_baseline"),
                           "tasks": 250}}
    selected_v2 = {"schema": SCHEMA_SELECTED, "release": spec["release"],
                   "selected": selected["selected"], "library": selected["library"]}
    return manifest, matrix, status, selected_v2, identity, (errors if not complete else [])


def write_payload(path: str, payload: dict, partial: bool) -> None:
    target = path.replace(".json", "_partial.json") if partial else path
    strictjson.dump(target, payload)


def check_equal(path: str, payload: dict) -> list[str]:
    if not os.path.isfile(path):
        return [f"missing {path}"]
    try:
        current = strictjson.load(path)
    except Exception as exc:  # noqa: BLE001
        return [f"invalid current {path}: {exc}"]
    if current != json.loads(strictjson.dumps(payload)):
        return [f"differs: {path}"]
    return []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--evidence-root", required=True)
    ap.add_argument("--selection", default=None)
    ap.add_argument("--identity", default=None)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    evidence_root = os.path.abspath(args.evidence_root)
    selection_path = args.selection or os.path.join(evidence_root, "EVIDENCE_SELECTION.json")
    identity_path = args.identity or os.path.join(root, "release", "release_identity.json")
    if not os.path.isfile(identity_path):
        print(f"missing identity file: {identity_path}", file=sys.stderr)
        return 2
    manifest, matrix, status, selected_v2, identity, errors = build(
        root, evidence_root, selection_path, identity_path)
    partial = bool(errors) or status["counts"]["missing"] > 0
    if args.check:
        diffs = []
        diffs += check_equal(os.path.join(root, "MANIFEST.json"), manifest)
        diffs += check_equal(os.path.join(root, "verification", "matrix.json"), matrix)
        diffs += check_equal(os.path.join(root, "verification", "status.json"), status)
        diffs += check_equal(os.path.join(root, "release", "selected_candidates.json"), selected_v2)
        print(json.dumps({"check": "ok" if not diffs else "diff", "differences": diffs[:20],
                          "errors": errors[:5], "partial": partial}, ensure_ascii=False))
        return 0 if not diffs else 1
    for rel, payload in (("MANIFEST.json", manifest),
                         ("verification/matrix.json", matrix),
                         ("verification/status.json", status),
                         ("release/selected_candidates.json", selected_v2)):
        write_payload(os.path.join(root, rel), payload, partial)
    print(json.dumps({"objects": len(manifest["objects"]), "cells": len(matrix["cells"]),
                      "counts": status["counts"], "partial": partial,
                      "errors": errors[:5]}, ensure_ascii=False))
    return 0 if not partial else 1


if __name__ == "__main__":
    raise SystemExit(main())
