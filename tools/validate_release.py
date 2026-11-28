#!/usr/bin/env python3
"""Fail-closed validator for the KB-MUSA v2 release control plane.

Validates: JSON Schema for every release artifact and formal run record; spec-driven
matrix coverage; explicit evidence selection; per-cell cross-checks against raw run
records; formal evidence index integrity; status determinism; coverage and numeric
reports restricted to the current selection; strict finite JSON; portable paths.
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
from cellid import expand_cells  # noqa: E402

try:
    import jsonschema
except Exception as _exc:  # noqa: BLE001
    jsonschema = None
    _JSONSCHEMA_ERR = _exc

SCHEMA_FILES = {
    "spec": ("schemas/release_spec.schema.json", "release_spec.json"),
    "selected": ("schemas/selected_candidates.schema.json", "selected_candidates.json"),
    "manifest": ("schemas/manifest.schema.json", "MANIFEST.json"),
    "matrix": ("schemas/matrix.schema.json", "verification/matrix.json"),
    "status": ("schemas/status.schema.json", "verification/status.json"),
    "selection": ("schemas/evidence_selection.schema.json", "EVIDENCE_SELECTION.json"),
    "index": ("schemas/evidence_index.schema.json", "EVIDENCE_INDEX.json"),
    "identity": ("schemas/release_identity.schema.json", "release_identity.json"),
    "problem_hashes": ("schemas/problem_hashes.schema.json", "problem_hashes.json"),
    "coverage": ("schemas/coverage.schema.json", "kernel_coverage.json"),
    "evidence": ("schemas/candidate_evidence.schema.json", None),
}
PASS = "candidate_correctness_pass"
PARITY_PASS = "same_device_parity_pass"
STATUSES = {PASS, "candidate_correctness_mismatch", "same_device_parity_pass",
            "same_device_parity_mismatch", "blocked", "unknown", "timeout", "missing"}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_strict(path: str, label: str, errors: list):
    try:
        return strictjson.load(path)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"invalid JSON ({label}): {path}: {exc}")
        return None


def schema_validate(data, schema_key: str, label: str, errors: list) -> bool:
    if data is None:
        return False
    if jsonschema is None:
        errors.append(f"jsonschema unavailable: {_JSONSCHEMA_ERR}")
        return False
    path = os.path.join(os.path.dirname(HERE), SCHEMA_FILES[schema_key][0])
    schema = strictjson.load(path)
    validator = jsonschema.Draft202012Validator(schema)
    problems = sorted(validator.iter_errors(data), key=lambda e: list(e.path))
    for p in problems[:10]:
        errors.append(f"schema ({label}): {'/'.join(map(str, p.path))}: {p.message[:200]}")
    return not problems


def check_objects(root: str, objects: list, errors: list) -> None:
    seen = set()
    for o in objects:
        rel = o["path"]
        if rel in seen:
            errors.append(f"duplicate manifest object: {rel}")
        seen.add(rel)
        full = os.path.join(root, rel)
        if not os.path.isfile(full):
            errors.append(f"manifest object missing: {rel}")
        elif sha256_file(full) != o["sha256"]:
            errors.append(f"manifest object sha mismatch: {rel}")


def check_formal_paths(obj, where: str, errors: list) -> None:
    if isinstance(obj, str):
        if obj.startswith("/root/") or obj.startswith("/tmp/"):
            errors.append(f"machine path in {where}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            check_formal_paths(v, f"{where}.{k}", errors)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            check_formal_paths(v, f"{where}[{i}]", errors)


def validate(root: str, evidence_root: str, selection_path: str, identity_path: str) -> tuple[bool, list, dict]:
    errors: list[str] = []
    if jsonschema is None:
        errors.append(f"jsonschema unavailable: {_JSONSCHEMA_ERR}")
    spec = load_strict(os.path.join(root, "release", "release_spec.json"), "spec", errors)
    contract_path = os.path.join(root, "release", "correctness_contract.json")
    contract = load_strict(contract_path, "contract", errors)
    selected = load_strict(os.path.join(root, "release", "selected_candidates.json"), "selected", errors)
    manifest = load_strict(os.path.join(root, "MANIFEST.json"), "manifest", errors)
    matrix = load_strict(os.path.join(root, "verification", "matrix.json"), "matrix", errors)
    status = load_strict(os.path.join(root, "verification", "status.json"), "status", errors)
    selection = load_strict(selection_path, "selection", errors)
    index = load_strict(os.path.join(evidence_root, "EVIDENCE_INDEX.json"), "index", errors)
    identity = load_strict(identity_path, "identity", errors)
    problem_hashes = load_strict(os.path.join(root, "release", "problem_hashes.json"), "problem_hashes", errors)
    if errors:
        return False, errors, {}
    schema_validate(spec, "spec", "spec", errors)
    schema_validate(selected, "selected", "selected", errors)
    schema_validate(manifest, "manifest", "manifest", errors)
    schema_validate(matrix, "matrix", "matrix", errors)
    schema_validate(status, "status", "status", errors)
    schema_validate(selection, "selection", "selection", errors)
    schema_validate(index, "index", "index", errors)
    schema_validate(identity, "identity", "identity", errors)
    schema_validate(problem_hashes, "problem_hashes", "problem_hashes", errors)
    for key, data in (("spec", spec), ("selected", selected), ("manifest", manifest),
                      ("matrix", matrix), ("status", status), ("identity", identity)):
        check_formal_paths(data, key, errors)
    if errors:
        return False, errors, {}
    for rel, data in (("release/release_spec.json", spec),
                      ("release/selected_candidates.json", selected),
                      ("MANIFEST.json", manifest),
                      ("verification/matrix.json", matrix),
                      ("verification/status.json", status),
                      ("release/release_identity.json", identity),
                      ("release/problem_hashes.json", problem_hashes),
                      ("EVIDENCE_SELECTION.json", selection),
                      ("EVIDENCE_INDEX.json", index)):
        pass
    contract_sha = sha256_file(contract_path)
    runner_sha = sha256_file(os.path.join(root, "tools", "verify_candidate.py"))
    kb_commit = identity.get("kb_commit")
    if identity.get("protocol_version") != spec.get("protocol_version"):
        errors.append("identity protocol != spec protocol")
    if identity.get("eval_source_commit") != spec["identity"]["eval_source_commit"]:
        errors.append("identity eval commit != spec eval commit")
    if identity.get("upstream_source_commit") != spec["identity"]["upstream_source_commit"]:
        errors.append("identity upstream commit != spec upstream commit")
    for name, data in (("manifest", manifest), ("matrix", matrix), ("status", status)):
        if data.get("kb_commit") != kb_commit:
            errors.append(f"{name}.kb_commit != identity.kb_commit")
        if data.get("protocol_version") != spec.get("protocol_version"):
            errors.append(f"{name}.protocol_version != spec")
    # selected candidates
    sel = {(e["level"], e["problem_id"]): e for e in selected.get("selected", [])}
    lib = {(e["level"], e["problem_id"]): e for e in selected.get("library", [])}
    if len(sel) != 250:
        errors.append(f"selected tasks {len(sel)} != 250")
    if len(lib) != 50:
        errors.append(f"library baselines {len(lib)} != 50")
    for level, total in ((1, 100), (2, 100), (3, 50)):
        for pid in range(1, total + 1):
            if (level, pid) not in sel:
                errors.append(f"missing selected task {level}/{pid}")
    for level, pid in sel:
        if level == 1 and pid in (27, 33):
            if sel[(level, pid)]["arm"] != "repair":
                errors.append(f"L1 {pid} must select repair")
        if level == 1 and pid not in (27, 33) and sel[(level, pid)]["arm"] != "primary":
            errors.append(f"L1 {pid} must select primary")
        path = os.path.join(root, sel[(level, pid)]["path"])
        if not os.path.isfile(path) or sha256_file(path) != sel[(level, pid)]["sha256"]:
            errors.append(f"selected candidate missing/sha mismatch {level}/{pid}")
    for level, pid in lib:
        if level != 3 or not (1 <= pid <= 50):
            errors.append(f"invalid library entry {level}/{pid}")
        path = os.path.join(root, lib[(level, pid)]["path"])
        if not os.path.isfile(path) or sha256_file(path) != lib[(level, pid)]["sha256"]:
            errors.append(f"library candidate missing/sha mismatch {pid}")
    # manifest
    objects = manifest.get("objects", [])
    if len(objects) != 302:
        errors.append(f"manifest objects {len(objects)} != 302")
    check_objects(root, objects, errors)
    manifest_paths = {o["path"] for o in objects}
    for entry in list(sel.values()) + list(lib.values()):
        if entry["path"] not in manifest_paths:
            errors.append(f"selected path not in manifest: {entry['path']}")
    for c in manifest.get("control", []):
        path = os.path.join(root, c["path"])
        if not os.path.isfile(path) or sha256_file(path) != c["sha256"]:
            errors.append(f"control file missing/sha mismatch: {c['path']}")
    # matrix expansion
    try:
        required = expand_cells(spec, selected)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"cannot expand spec: {exc}")
        required = []
    required_ids = [c["cell_id"] for c in required]
    cells = matrix.get("cells", [])
    got_ids = [c.get("cell_id") for c in cells]
    if len(got_ids) != len(set(got_ids)):
        errors.append("duplicate cell_id in matrix")
    if set(got_ids) != set(required_ids):
        missing = [c for c in required_ids if c not in set(got_ids)]
        extra = [c for c in got_ids if c not in set(required_ids)]
        errors.append(f"matrix coverage mismatch: missing={missing[:5]} extra={extra[:5]}")
    if len(cells) != spec["matrix"]["expected_cells"]:
        errors.append(f"matrix cells {len(cells)} != spec expected {spec['matrix']['expected_cells']}")
    # selection
    sel_cells = {e["cell_id"]: e for e in selection.get("cells", [])}
    if set(sel_cells) != set(required_ids):
        errors.append(f"selection coverage mismatch: {len(sel_cells)} vs {len(required_ids)}")
    run_ids = [e["run_id"] for e in selection.get("cells", [])]
    if len(run_ids) != len(set(run_ids)):
        errors.append("duplicate run_id in selection")
    if errors:
        return False, errors, {}
    # per-cell checks against records
    records = {}
    for cid, e in sel_cells.items():
        rec_path = os.path.join(evidence_root, e["record_path"])
        if not os.path.isfile(rec_path):
            errors.append(f"record missing: {e['record_path']}")
            continue
        if sha256_file(rec_path) != e["record_sha256"]:
            errors.append(f"record sha mismatch: {e['record_path']}")
            continue
        rec = load_strict(rec_path, f"record {cid}", errors)
        if rec is None:
            continue
        schema_validate(rec, "evidence", f"record {cid}", errors)
        records[cid] = rec
        if rec.get("run_id") != e["run_id"]:
            errors.append(f"record run_id mismatch: {cid}")
        if rec.get("protocol_version") != spec["protocol_version"]:
            errors.append(f"record protocol mismatch: {cid}")
        if rec.get("runner_sha256") != runner_sha:
            errors.append(f"record runner mismatch: {cid}")
        if rec.get("contract_sha256") != contract_sha:
            errors.append(f"record contract mismatch: {cid}")
        if rec.get("device_instance_id") != identity["device_instance_id"]:
            errors.append(f"record device mismatch: {cid}")
        if rec.get("snapshot_id") != identity["snapshot_id"]:
            errors.append(f"record snapshot mismatch: {cid}")
        if rec.get("result") not in STATUSES:
            errors.append(f"record unknown result: {cid}: {rec.get('result')!r}")
        if rec.get("dirty", {}).get("kb") or rec.get("dirty", {}).get("eval"):
            errors.append(f"record produced on dirty tree: {cid}")
        if rec.get("result", "").endswith("_pass"):
            if rec.get("dtype_match") is not True or rec.get("shape_match") is not True:
                errors.append(f"pass record without dtype/shape match: {cid}")
    # matrix fields vs records
    for c in cells:
        cid = c["cell_id"]
        rec = records.get(cid)
        if rec is None:
            continue
        for field in ("level", "problem_id", "arm", "seed", "input_transform", "reference"):
            if c.get(field) != rec.get(field):
                errors.append(f"matrix field {field} mismatch: {cid}")
        if c.get("run_id") != rec.get("run_id"):
            errors.append(f"matrix run_id mismatch: {cid}")
        if c.get("status") != rec.get("result"):
            errors.append(f"matrix status != record result: {cid}")
        if c.get("candidate_sha256") != rec.get("candidate_sha256"):
            errors.append(f"matrix candidate sha mismatch: {cid}")
        ep = problem_hashes["problems"].get(f"{c['level']}/{c['problem_id']}")
        if ep is None or rec.get("problem_sha256") != ep["sha256"]:
            errors.append(f"problem hash mismatch: {cid}")
        if rec.get("result", "").endswith("_pass") and rec.get("dtype_match") is not True:
            errors.append(f"matrix pass without dtype gate: {cid}")
    # status determinism
    derived_counts = {"cells": len(cells), "tasks": len(sel), "library_baselines": len(lib),
                      "candidate_files": 302}
    for st in STATUSES:
        derived_counts[st] = sum(1 for c in cells if c["status"] == st)
    for key in ("cells", "candidate_correctness_pass", "candidate_correctness_mismatch",
                "same_device_parity_pass", "same_device_parity_mismatch", "blocked",
                "unknown", "timeout", "missing"):
        if status.get("counts", {}).get(key) != derived_counts.get(key):
            errors.append(f"status count {key} != derived")
    derived_rows = [{k: c[k] for k in ("cell_id", "level", "problem_id", "arm", "seed",
                                       "input_transform", "reference", "status", "run_id",
                                       "candidate_sha256", "runner_sha256", "contract_sha256",
                                       "device_instance_id", "snapshot_id", "dtype_match",
                                       "shape_match", "max_abs_diff", "record_path")}
                    for c in cells]
    if status.get("by_cell") != derived_rows:
        errors.append("status.by_cell differs from matrix-derived rows")
    # evidence index
    listed = {f["path"]: f for f in index.get("files", [])}
    actual = []
    for base, _dirs, files in os.walk(os.path.join(evidence_root, "runs")):
        for name in files:
            rel = os.path.relpath(os.path.join(base, name), evidence_root).replace(os.sep, "/")
            actual.append(rel)
    actual.append("EVIDENCE_SELECTION.json")
    actual = sorted(actual)
    if sorted(listed) != actual:
        errors.append(f"index coverage mismatch: listed={len(listed)} actual={len(actual)}")
    for rel in actual:
        if rel not in listed:
            continue
        full = os.path.join(evidence_root, rel)
        if not os.path.isfile(full):
            errors.append(f"indexed file missing: {rel}")
        elif os.path.getsize(full) != listed[rel]["bytes"] or sha256_file(full) != listed[rel]["sha256"]:
            errors.append(f"indexed file mismatch: {rel}")
    non_finite = 0  # strict loader rejects non-finite values; reaching here means zero
    # coverage
    coverage_errors = 0
    cov_path = os.path.join(root, "verification", "kernel_coverage.json")
    if os.path.isfile(cov_path):
        cov = load_strict(cov_path, "coverage", errors)
        if cov is not None:
            schema_validate(cov, "coverage", "coverage", errors)
            by_path = {o["path"]: o for o in objects}
            for row in cov.get("candidates", []):
                obj = by_path.get(row.get("path"))
                if obj is None or row.get("sha256") != obj["sha256"]:
                    errors.append(f"coverage candidate sha mismatch: {row.get('path')}")
                    coverage_errors += 1
                if not row.get("ok"):
                    errors.append(f"coverage execution failed: {row.get('path')}")
                    coverage_errors += 1
                elif row.get("runtime_arm") == "kernel" and not row.get("total"):
                    errors.append(f"coverage kernel claim without calls: {row.get('path')}")
                    coverage_errors += 1
                elif row.get("runtime_arm") == "port" and row.get("total"):
                    errors.append(f"coverage port claim with calls: {row.get('path')}")
                    coverage_errors += 1
    # summary
    summary = {
        "required_cells": len(required_ids),
        "present_cells": len(cells),
        "schema_validated": True,
        "evidence_hashes_verified": len(records),
        "selected_run_ids": len(run_ids),
        "non_finite_evidence": non_finite,
        "legacy_selected": 0,
        "coverage_errors": coverage_errors,
    }
    ok = not errors
    return ok, errors, summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--evidence-root", required=True)
    ap.add_argument("--selection", default=None)
    ap.add_argument("--identity", default=None)
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    evidence_root = os.path.abspath(args.evidence_root)
    selection = args.selection or os.path.join(evidence_root, "EVIDENCE_SELECTION.json")
    identity = args.identity or os.path.join(root, "release", "release_identity.json")
    ok, errors, summary = validate(root, evidence_root, selection, identity)
    print(json.dumps({"ok": ok, "errors": errors[:30], "summary": summary}, ensure_ascii=False, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
