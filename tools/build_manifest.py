#!/usr/bin/env python3
"""Build the KB-MUSA v3 release control plane from an explicit evidence selection.

The matrix is expanded from the release spec, never from hardcoded dimensions.
A selected cell is only a pass if its raw record satisfies the frozen semantic
gates (raw dtype/shape/structure/count, tolerance identity, finite metrics,
formal flag, clean tree, full commits and a complete dependency closure).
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

SCHEMA_MANIFEST = "kb_musa_manifest/4.0.0"
SCHEMA_SELECTED = "kb_musa_selected/4.0.0"
SCHEMA_MATRIX = "kb_musa_matrix/4.0.0"
SCHEMA_STATUS = "kb_musa_status/4.0.0"
PROTOCOL = "kb-musa-v4"
GROUPS = ["level1", "level2", "level3", "solutions/level1", "solutions/l3_library"]
STATUSES = {"candidate_correctness_pass", "candidate_correctness_mismatch",
            "same_device_parity_pass", "same_device_parity_mismatch",
            "blocked", "unknown", "timeout", "missing"}
REQUIRED_DEPS = ["runner", "contract", "spec", "eval_correctness", "eval_musa_extension",
                 "tools/kb_ops_lib.py", "tools/gen_l2_ops.py", "tools/gen_l3.py"]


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
        level = {"level1": 1, "level2": 2, "level3": 3, "solutions/level1": 1,
                 "solutions/l3_library": 3}[group]
        for path in sorted(glob.glob(os.path.join(root, group, "problem_*", "model_new.py"))):
            rel = os.path.relpath(path, root).replace(os.sep, "/")
            pid = int(os.path.basename(os.path.dirname(path)).split("_")[1])
            rows.append({"path": rel, "object_type": object_type_of(group), "level": level,
                         "problem_id": pid, "sha256": sha256_file(path)})
    return rows


def safe_record_path(evidence_root: str, rel: str) -> tuple[str | None, str | None]:
    if not isinstance(rel, str) or not rel:
        return None, "empty record_path"
    if os.path.isabs(rel) or "\\" in rel or rel.startswith("../") or "/../" in f"/{rel}/":
        return None, f"non-canonical record_path: {rel}"
    parts = rel.split("/")
    if len(parts) != 3 or parts[0] != "runs" or parts[2] != "record.json":
        return None, f"record_path must be runs/<run_id>/record.json: {rel}"
    full = os.path.realpath(os.path.join(evidence_root, rel))
    root_real = os.path.realpath(evidence_root)
    if os.path.commonpath([full, root_real]) != root_real:
        return None, f"record_path escapes evidence root: {rel}"
    if not os.path.isfile(full):
        return None, f"missing record: {rel}"
    return full, None



def _finite(value):
    import math
    return isinstance(value, (int, float)) and math.isfinite(value)


def _output_metadata_error(rec):
    n = rec.get("output_count")
    outs = rec.get("outputs")
    refs = rec.get("reference_outputs")
    raw = rec.get("raw_dtypes")
    rraw = rec.get("reference_raw_dtypes")
    if not isinstance(n, int) or n < 0:
        return "bad output_count"
    for value in (outs, refs, raw, rraw):
        if not isinstance(value, list):
            return "missing output metadata array"
    if not (len(outs) == len(refs) == len(raw) == len(rraw) == n):
        return "output metadata length mismatch"
    if n > 0:
        if [o.get("dtype") for o in outs] != raw:
            return "outputs dtype != raw_dtypes"
        if [o.get("dtype") for o in refs] != rraw:
            return "reference dtype != reference_raw_dtypes"
        if [list(o.get("shape", [])) for o in outs] != [list(o.get("shape", [])) for o in refs]:
            return "candidate/reference shape arrays mismatch"
    return None


def _semantic_result_error(rec):
    status = rec.get("result")
    kind = rec.get("kind")
    ref = rec.get("reference")
    if kind == "same_device_parity":
        if ref != "musa_upstream_parity":
            return "parity kind/reference mismatch"
        if status == "candidate_correctness_pass":
            return "parity record claims candidate pass"
    elif kind == "candidate":
        if ref != "cpu_fp32":
            return "candidate kind/reference mismatch"
        if status == "same_device_parity_pass":
            return "candidate record claims parity pass"
    else:
        return "invalid kind"
    if status in ("candidate_correctness_pass", "same_device_parity_pass"):
        if not (rec.get("dtype_match") is True and rec.get("shape_match") is True
                and rec.get("structure_match") is True and rec.get("count_match") is True
                and rec.get("allclose") is True and (rec.get("output_count") or 0) > 0):
            return "pass without raw gates"
        if not _finite(rec.get("max_abs_diff")):
            return "pass without finite max_abs_diff"
        mode = rec.get("comparison_mode")
        if mode == "float_tolerance":
            if not _finite(rec.get("relative_error")):
                return "float pass without finite relative_error"
            worst = rec.get("worst_error") or {}
            margin = worst.get("min_tolerance_margin")
            if not _finite(margin) or margin < 0:
                return "float pass with missing/negative tolerance margin"
        elif mode == "exact":
            if rec.get("mismatch_count") != 0:
                return "exact pass with non-zero mismatch_count"
            if rec.get("first_diff") is not None:
                return "exact pass with a recorded first_diff"
        else:
            return "pass without comparison_mode"
    return None


def _identity_error(rec, cell, identity, problem_hashes, objects_map, root, evidence_root):
    if rec.get("candidate_path") != cell["candidate_path"]:
        return "candidate_path mismatch"
    obj = objects_map.get(cell["candidate_path"])
    if obj is None:
        return "candidate_path not in manifest"
    if rec.get("object_type") != obj.get("object_type"):
        return "object_type mismatch"
    expected = problem_hashes["problems"].get(f"{cell['level']}/{cell['problem_id']}")
    if expected is None or rec.get("problem_file") != os.path.basename(expected.get("file", "")):
        return "problem_file mismatch"
    for key in ("evidence_code_commit", "eval_source_commit", "upstream_source_commit"):
        value = rec.get(key)
        if not isinstance(value, str) or len(value) != 40 or any(c not in "0123456789abcdef" for c in value):
            return f"{key} is not a full 40-hex commit"
    if rec.get("eval_source_commit") != identity.get("eval_source_commit"):
        return "eval commit mismatch"
    if rec.get("upstream_source_commit") != identity.get("upstream_source_commit"):
        return "upstream commit mismatch"
    if rec.get("evidence_code_commit") != identity.get("kb_commit"):
        return "evidence-code commit mismatch"
    if rec.get("device_mode") != "musa":
        return "device_mode is not musa"
    env = rec.get("environment") or {}
    for key in ("python", "torch", "torch_musa", "driver"):
        if env.get(key) != (identity.get("environment") or {}).get(key):
            return f"environment {key} mismatch"
    batch_id = rec.get("batch_id")
    if not isinstance(batch_id, str) or not batch_id:
        return "missing batch_id"
    batch_dir = os.path.join(evidence_root, "batches", batch_id)
    batch_json = os.path.join(batch_dir, "batch.json")
    if not os.path.isfile(batch_json):
        return "batch.json missing"
    try:
        batch = strictjson.load(batch_json)
    except Exception:  # noqa: BLE001
        return "batch.json invalid"
    if rec.get("run_id") not in batch.get("run_ids", []):
        return "record not listed in its batch"
    for name in ("stdout.log", "stderr.log"):
        if not os.path.isfile(os.path.join(batch_dir, name)):
            return f"batch {name} missing"
    rec_dir = os.path.dirname(os.path.join(evidence_root, "runs", rec.get("run_id", ""), "record.json"))
    for name in (".child.json", ".child.out", ".child.err"):
        if not os.path.isfile(os.path.join(rec_dir, name)):
            return f"per-run raw file missing: {name}"
    return None

def derive_cell(cell: dict, entry: dict | None, evidence_root: str, root: str,
                spec: dict, identity: dict, contract: dict, contract_sha: str,
                runner_sha: str, problem_hashes: dict, actual_deps: dict,
                objects_map: dict, errors: list) -> dict:
    base = dict(cell)
    base["object_type"] = (objects_map.get(cell["candidate_path"]) or {}).get("object_type")
    base.update({"run_id": None, "status": "missing", "result": None,
                 "dtype_match": None, "shape_match": None, "structure_match": None,
                 "count_match": None, "allclose": None, "output_count": None,
                 "max_abs_diff": None, "relative_error": None, "tolerance": None,
                 "runner_sha256": None, "contract_sha256": None,
                 "evidence_code_commit": None, "device_instance_id": None,
                 "snapshot_id": None, "record_path": None, "record_sha256": None,
                 "problem_file": None, "problem_sha256": None, "output_structure": None,
                 "raw_dtypes": None, "reference_raw_dtypes": None,
                 "worst_error": None, "error": None})
    if entry is None:
        return base
    rel = entry.get("record_path")
    full, err = safe_record_path(evidence_root, rel)
    if err:
        errors.append(f"{cell['cell_id']}: {err}")
        base["error"] = err
        return base
    if sha256_file(full) != entry.get("record_sha256"):
        errors.append(f"{cell['cell_id']}: record sha mismatch")
        base["error"] = "record_sha_mismatch"
        return base
    try:
        rec = strictjson.load(full)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"{cell['cell_id']}: invalid record JSON: {exc}")
        base["error"] = "invalid_record"
        return base
    base.update({"run_id": rec.get("run_id"), "record_path": rel,
                 "record_sha256": entry.get("record_sha256"),
                 "result": rec.get("result"), "problem_file": rec.get("problem_file"),
                 "problem_sha256": rec.get("problem_sha256"),
                 "runner_sha256": rec.get("runner_sha256"),
                 "contract_sha256": rec.get("contract_sha256"),
                 "evidence_code_commit": rec.get("evidence_code_commit"),
                 "device_instance_id": rec.get("device_instance_id"),
                 "snapshot_id": rec.get("snapshot_id"),
                 "dtype_match": rec.get("dtype_match"), "shape_match": rec.get("shape_match"),
                 "structure_match": rec.get("structure_match"),
                 "count_match": rec.get("count_match"), "allclose": rec.get("allclose"),
                 "output_count": rec.get("output_count"), "max_abs_diff": rec.get("max_abs_diff"),
                 "relative_error": rec.get("relative_error"), "tolerance": rec.get("tolerance"),
                 "output_structure": rec.get("output_structure"),
                 "raw_dtypes": rec.get("raw_dtypes"),
                 "reference_raw_dtypes": rec.get("reference_raw_dtypes"),
                 "worst_error": rec.get("worst_error")})
    status = rec.get("result")
    fail = None
    if status not in STATUSES or status == "missing":
        fail = f"unknown result {status!r}"
    if rec.get("protocol_version") != PROTOCOL:
        fail = "protocol mismatch"
    if rec.get("formal") is not True:
        fail = "non-formal record"
    if rec.get("runner_sha256") != runner_sha:
        fail = "runner mismatch"
    if rec.get("contract_sha256") != contract_sha:
        fail = "contract mismatch"
    if rec.get("candidate_sha256") != cell["candidate_sha256"]:
        fail = "candidate sha mismatch"
    expected_problem = problem_hashes["problems"].get(f"{cell['level']}/{cell['problem_id']}")
    if expected_problem is None or rec.get("problem_sha256") != expected_problem["sha256"]:
        fail = "problem hash mismatch"
    if rec.get("evidence_code_commit") != identity.get("kb_commit"):
        fail = "evidence-code commit mismatch"
    if rec.get("eval_source_commit") != identity.get("eval_source_commit"):
        fail = "eval commit mismatch"
    if rec.get("upstream_source_commit") != identity.get("upstream_source_commit"):
        fail = "upstream commit mismatch"
    if rec.get("device_instance_id") != identity.get("device_instance_id"):
        fail = "device mismatch"
    if rec.get("snapshot_id") != identity.get("snapshot_id"):
        fail = "snapshot mismatch"
    if rec.get("dirty", {}).get("kb") or rec.get("dirty", {}).get("eval"):
        fail = "dirty tree"
    tol = rec.get("tolerance") or {}
    contract_tol = contract["tolerance"]
    if (tol.get("atol") != contract_tol["atol"] or tol.get("rtol") != contract_tol["rtol"]
            or tol.get("contract_sha256") != contract_sha):
        fail = "tolerance identity mismatch"
    deps = rec.get("dependency_hashes") or {}
    for key in REQUIRED_DEPS:
        if key in actual_deps and deps.get(key) != actual_deps[key]:
            fail = f"dependency mismatch: {key}"
    for key, value in deps.items():
        if key.startswith("torchada/"):
            continue
        if key in actual_deps and value != actual_deps[key]:
            fail = f"dependency mismatch: {key}"
    if not any(k.startswith("torchada/") for k in deps):
        fail = "torchada dependency missing"
    for field in ("level", "problem_id", "arm", "seed", "input_transform", "reference"):
        if rec.get(field) != cell[field]:
            fail = f"record field {field} mismatch"
    if rec.get("kind") not in ("candidate", "same_device_parity"):
        fail = "invalid kind"
    if cell["reference"] == "musa_upstream_parity":
        if rec.get("kind") != "same_device_parity":
            fail = "parity kind mismatch"
    else:
        if rec.get("kind") != "candidate":
            fail = "candidate kind mismatch"
    if status in ("candidate_correctness_pass", "same_device_parity_pass"):
        if not (rec.get("dtype_match") is True and rec.get("shape_match") is True
                and rec.get("structure_match") is True and rec.get("count_match") is True
                and rec.get("allclose") is True and (rec.get("output_count") or 0) > 0):
            fail = "pass without raw structure/dtype/shape/allclose gates"
        max_abs = rec.get("max_abs_diff")
        if not isinstance(max_abs, (int, float)) or max_abs != max_abs:
            fail = "pass without finite max_abs_diff"
        for key in ("nan_counts", "inf_counts"):
            counts = rec.get(key) or {}
            if any(int(v) != 0 for v in counts.values() if isinstance(v, (int, float))):
                fail = f"pass with non-zero {key}"
    meta = _output_metadata_error(rec)
    if meta and fail is None:
        fail = meta
    err = _semantic_result_error(rec)
    if err and fail is None:
        fail = err
    err = _identity_error(rec, cell, identity, problem_hashes, objects_map, root, evidence_root)
    if err and fail is None:
        fail = err
    if fail:
        errors.append(f"{cell['cell_id']}: {fail}")
        base["status"] = "blocked"
        base["error"] = fail
        return base
    base["status"] = status
    return base


def build(root, evidence_root, selection_path, identity_path, eval_repo):
    errors: list[str] = []
    spec = strictjson.load(os.path.join(root, "release", "release_spec.json"))
    contract = strictjson.load(os.path.join(root, "release", "correctness_contract.json"))
    selected = strictjson.load(os.path.join(root, "release", "selected_candidates.json"))
    problem_hashes = strictjson.load(os.path.join(root, "release", "problem_hashes.json"))
    identity = strictjson.load(identity_path)
    selection = strictjson.load(selection_path)
    contract_sha = sha256_file(os.path.join(root, "release", "correctness_contract.json"))
    runner_sha = sha256_file(os.path.join(root, "tools", "verify_candidate.py"))
    actual_deps = {"runner": runner_sha, "contract": contract_sha,
                   "spec": sha256_file(os.path.join(root, "release", "release_spec.json"))}
    for rel in ("tools/kb_ops_lib.py", "tools/gen_l2_ops.py", "tools/gen_l3.py"):
        actual_deps[rel] = sha256_file(os.path.join(root, rel))
    if eval_repo:
        for key, rel in (("eval_correctness", "src/kernelbench/correctness.py"),
                         ("eval_musa_extension", "src/kernelbench/musa_extension.py")):
            actual_deps[key] = sha256_file(os.path.join(eval_repo, rel))
    if identity.get("protocol_version") != PROTOCOL:
        errors.append("identity protocol != kb-musa-v4")
    objects = collect_objects(root)
    objects_map = {o["path"]: o for o in objects}
    cells = expand_cells(spec, selected)
    entries = {e["cell_id"]: e for e in selection.get("cells", [])}
    extra = sorted(set(entries) - {c["cell_id"] for c in cells})
    if extra:
        errors.append(f"selection has extra cells: {extra[:5]}")
    matrix_cells = [derive_cell(c, entries.get(c["cell_id"]), evidence_root, root, spec,
                                identity, contract, contract_sha, runner_sha,
                                problem_hashes, actual_deps, objects_map, errors) for c in cells]
    counts = {}
    for c in matrix_cells:
        counts[c["status"]] = counts.get(c["status"], 0) + 1
    partial = bool(errors) or counts.get("missing", 0) > 0
    kb_commit = identity["kb_commit"]
    matrix = {"schema": SCHEMA_MATRIX, "release": spec["release"], "protocol_version": PROTOCOL,
              "kb_commit": kb_commit, "contract_sha256": contract_sha, "runner_sha256": runner_sha,
              "cells": matrix_cells}
    status = {"schema": SCHEMA_STATUS, "release": spec["release"], "protocol_version": PROTOCOL,
              "kb_commit": kb_commit,
              "counts": {"cells": len(matrix_cells), "tasks": len(selected["selected"]),
                         "library_baselines": len(selected["library"]), "candidate_files": 302,
                         "candidate_correctness_pass": counts.get("candidate_correctness_pass", 0),
                         "candidate_correctness_mismatch": counts.get("candidate_correctness_mismatch", 0),
                         "same_device_parity_pass": counts.get("same_device_parity_pass", 0),
                         "same_device_parity_mismatch": counts.get("same_device_parity_mismatch", 0),
                         "blocked": counts.get("blocked", 0), "unknown": counts.get("unknown", 0),
                         "timeout": counts.get("timeout", 0), "missing": counts.get("missing", 0)},
              "by_cell": [{k: c[k] for k in ("cell_id", "level", "problem_id", "arm", "seed",
                                             "input_transform", "reference", "status", "run_id",
                                             "candidate_sha256", "runner_sha256", "contract_sha256",
                                             "evidence_code_commit", "device_instance_id",
                                             "snapshot_id", "dtype_match", "shape_match",
                                             "structure_match", "count_match", "allclose",
                                             "output_count", "max_abs_diff", "tolerance",
                                             "record_path", "record_sha256", "worst_error", "error")}
                          for c in matrix_cells]}
    control = ["release/release_spec.json", "release/correctness_contract.json",
               "release/problem_hashes.json", "release/release_identity.json",
               "release/families.json",
               "release/provenance.json"]
    for rel in sorted(glob.glob(os.path.join(root, "release", "approvals", "*.md"))):
        control.append(os.path.relpath(rel, root).replace(os.sep, "/"))
    for rel in sorted(glob.glob(os.path.join(root, "schemas", "*.json"))):
        control.append(os.path.relpath(rel, root).replace(os.sep, "/"))
    for rel in sorted(glob.glob(os.path.join(root, "tools", "*.py"))):
        control.append(os.path.relpath(rel, root).replace(os.sep, "/"))
    for rel in sorted(glob.glob(os.path.join(root, "tests", "*.py"))):
        control.append(os.path.relpath(rel, root).replace(os.sep, "/"))
    for rel in ("environment.lock.json", "environment.conda-explicit.txt",
                "environment.pip-freeze.txt", ".github/workflows/ci.yml"):
        if os.path.isfile(os.path.join(root, rel)):
            control.append(rel)
    control_rows = [{"path": rel, "sha256": sha256_file(os.path.join(root, rel))}
                    for rel in control if os.path.isfile(os.path.join(root, rel))]
    manifest = {"schema": SCHEMA_MANIFEST, "release": spec["release"], "protocol_version": PROTOCOL,
                "kb_commit": kb_commit, "objects": objects, "control": control_rows,
                "counts": {"objects": len(objects), "candidate_files": len(objects),
                           "primary_candidate": sum(1 for o in objects if o["object_type"] == "primary_candidate"),
                           "repair_candidate": sum(1 for o in objects if o["object_type"] == "repair_candidate"),
                           "library_baseline": sum(1 for o in objects if o["object_type"] == "library_baseline"),
                           "tasks": 250}}
    selected_v3 = {"schema": SCHEMA_SELECTED, "release": spec["release"],
                   "selected": selected["selected"], "library": selected["library"]}
    return manifest, matrix, status, selected_v3, partial, errors


def write_payload(path, payload, partial):
    target = path.replace(".json", "_partial.json") if partial else path
    strictjson.dump(target, payload)


def check_equal(path, payload):
    if not os.path.isfile(path):
        return [f"missing {path}"]
    try:
        current = strictjson.load(path)
    except Exception as exc:  # noqa: BLE001
        return [f"invalid {path}: {exc}"]
    if current != json.loads(strictjson.dumps(payload)):
        return [f"differs: {path}"]
    return []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--evidence-root", required=True)
    ap.add_argument("--selection", default=None)
    ap.add_argument("--identity", default=None)
    ap.add_argument("--eval-repo", default=os.environ.get("KB_EVAL_REPO"))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    evidence_root = os.path.abspath(args.evidence_root)
    selection_path = args.selection or os.path.join(evidence_root, "EVIDENCE_SELECTION.json")
    identity_path = args.identity or os.path.join(root, "release", "release_identity.json")
    manifest, matrix, status, selected_v3, partial, errors = build(
        root, evidence_root, selection_path, identity_path, args.eval_repo)
    if args.check:
        diffs = []
        diffs += check_equal(os.path.join(root, "MANIFEST.json"), manifest)
        diffs += check_equal(os.path.join(root, "verification", "matrix.json"), matrix)
        diffs += check_equal(os.path.join(root, "verification", "status.json"), status)
        diffs += check_equal(os.path.join(root, "release", "selected_candidates.json"), selected_v3)
        bad = bool(diffs or errors or partial)
        print(json.dumps({"check": "failed" if bad else "ok", "differences": diffs[:20],
                          "errors": errors[:20], "partial": partial}, ensure_ascii=False))
        return 1 if bad else 0
    for rel, payload in (("MANIFEST.json", manifest), ("verification/matrix.json", matrix),
                         ("verification/status.json", status),
                         ("release/selected_candidates.json", selected_v3)):
        write_payload(os.path.join(root, rel), payload, partial)
    print(json.dumps({"objects": len(manifest["objects"]), "cells": len(matrix["cells"]),
                      "counts": status["counts"], "partial": partial,
                      "errors": errors[:10]}, ensure_ascii=False))
    return 0 if not partial else 1


if __name__ == "__main__":
    raise SystemExit(main())
