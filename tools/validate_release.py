#!/usr/bin/env python3
"""Fail-closed validator for the KB-MUSA v3 release control plane.

Checks every formal object (not only the selected record), the complete evidence
index, path safety, spec-driven matrix coverage via an independent expander,
raw-dtype/structure semantics, full identity/dependency binding, required reports
and status determinism.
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

try:
    import jsonschema
except Exception as _exc:  # noqa: BLE001
    jsonschema = None
    _JSONSCHEMA_ERR = _exc

PROTOCOL = "kb-musa-v4"
PASS = "candidate_correctness_pass"
PARITY_PASS = "same_device_parity_pass"
STATUSES = {PASS, "candidate_correctness_mismatch", "same_device_parity_pass",
            "same_device_parity_mismatch", "blocked", "unknown", "timeout", "missing"}
SCHEMAS = {
    "spec": "schemas/release_spec.schema.json",
    "selected": "schemas/selected_candidates.schema.json",
    "manifest": "schemas/manifest.schema.json",
    "matrix": "schemas/matrix.schema.json",
    "status": "schemas/status.schema.json",
    "selection": "schemas/evidence_selection.schema.json",
    "index": "schemas/evidence_index.schema.json",
    "identity": "schemas/release_identity.schema.json",
    "problem_hashes": "schemas/problem_hashes.schema.json",
    "coverage": "schemas/coverage.schema.json",
    "numeric": "schemas/numeric_report.schema.json",
    "audit": "schemas/static_audit.schema.json",
    "batch": "schemas/batch.schema.json",
    "families": "schemas/families.schema.json",
    "evidence": "schemas/candidate_evidence.schema.json",
}
REQUIRED_DEPS = ["runner", "contract", "spec", "eval_correctness", "eval_musa_extension",
                 "tools/kb_ops_lib.py", "tools/gen_l2_ops.py", "tools/gen_l3.py"]
REQUIRED_FILES = ["MANIFEST.json", "release/release_spec.json", "release/correctness_contract.json",
                  "release/selected_candidates.json", "release/problem_hashes.json",
                  "release/release_identity.json", "verification/matrix.json",
                  "verification/status.json", "verification/kernel_coverage.json",
                  "verification/numeric_report.json", "verification/static_audit.json",
                  "release/families.json"]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_rel(path: str) -> bool:
    return (isinstance(path, str) and path and not os.path.isabs(path)
            and "\\" not in path and not path.startswith("../")
            and "/../" not in f"/{path}/" and path == os.path.normpath(path).replace(os.sep, "/"))



def _finite(value):
    import math
    return isinstance(value, (int, float)) and math.isfinite(value)


def _output_meta_error(rec):
    n = rec.get("output_count")
    arrays = [rec.get("outputs"), rec.get("reference_outputs"),
              rec.get("raw_dtypes"), rec.get("reference_raw_dtypes")]
    if not isinstance(n, int) or n < 0:
        return "bad output_count"
    if not all(isinstance(a, list) for a in arrays):
        return "missing output metadata array"
    if len({len(a) for a in arrays} | {n}) != 1:
        return "output metadata length mismatch"
    if n > 0:
        outs, refs, raw, rraw = arrays
        if [o.get("dtype") for o in outs] != raw:
            return "outputs dtype != raw_dtypes"
        if [o.get("dtype") for o in refs] != rraw:
            return "reference dtype mismatch"
        if [list(o.get("shape", [])) for o in outs] != [list(o.get("shape", [])) for o in refs]:
            return "candidate/reference shape mismatch"
    return None


def _semantic_error(rec):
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
            margin = (rec.get("worst_error") or {}).get("min_tolerance_margin")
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


def _record_identity_error(rec, cell, identity, problem_hashes, objects, ev):
    if cell is not None:
        if rec.get("candidate_path") != cell["candidate_path"]:
            return "candidate_path mismatch"
        if rec.get("level") != cell["level"] or rec.get("problem_id") != cell["problem_id"]:
            return "level/problem mismatch"
        if rec.get("arm") != cell["arm"] or rec.get("seed") != cell["seed"]:
            return "arm/seed mismatch"
        if rec.get("input_transform") != cell["input_transform"]:
            return "transform mismatch"
        if rec.get("reference") != cell["reference"]:
            return "reference mismatch"
    obj = objects.get(rec.get("candidate_path"))
    if obj is None:
        return "candidate_path not in manifest"
    if rec.get("object_type") != obj.get("object_type"):
        return "object_type mismatch"
    expected = problem_hashes["problems"].get(f"{rec.get('level')}/{rec.get('problem_id')}")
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
    batch_dir = os.path.join(ev, "batches", batch_id)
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
    rec_dir = os.path.dirname(os.path.join(ev, "runs", rec.get("run_id", ""), "record.json"))
    for name in (".child.json", ".child.out", ".child.err"):
        if not os.path.isfile(os.path.join(rec_dir, name)):
            return f"per-run raw file missing: {name}"
    return None

def independent_expand(spec: dict, selected: dict) -> list[dict]:
    """Independent spec expander (intentionally not importing tools.cellid)."""
    tasks = {(e["level"], e["problem_id"]): e for e in selected["selected"]}
    lib = {(e["level"], e["problem_id"]): e for e in selected["library"]}
    out = []
    seen = set()
    for sset in spec["matrix"]["selection_sets"]:
        ref = sset["reference"]
        if ref not in ("cpu_fp32", "musa_upstream_parity"):
            raise ValueError(f"bad reference {ref}")
        for transform in sset["input_transforms"]:
            if transform != "none":
                raise ValueError(f"bad transform {transform}")
            for seed in sset["seeds"]:
                if not isinstance(seed, int) or seed < 0:
                    raise ValueError(f"bad seed {seed}")
                if sset["id"] == "task":
                    rows = [(k, e) for k, e in tasks.items() if e["arm"] in sset["arms"]]
                elif sset["id"] == "library":
                    rows = [((3, k[1]), e) for k, e in lib.items()]
                elif sset["id"] == "parity":
                    rows = []
                    for pid in sset["problems"]:
                        for label in sset["arms"]:
                            entry = tasks.get((3, pid)) if label == "primary" else lib.get((3, pid))
                            if entry is None:
                                raise ValueError(f"parity {pid}/{label} missing")
                            rows.append(((3, pid), entry))
                else:
                    raise ValueError(f"bad selection set {sset['id']}")
                for (level, pid), e in rows:
                    arm = e["arm"] if sset["id"] != "parity" else f"parity-{e['arm']}"
                    cid = f"{level}-{pid:03d}-{arm}-s{seed}-{transform}-{ref}"
                    if cid in seen:
                        raise ValueError(f"duplicate {cid}")
                    seen.add(cid)
                    out.append({"cell_id": cid, "level": level, "problem_id": pid, "arm": arm,
                                "seed": seed, "input_transform": transform, "reference": ref,
                                "candidate_path": e["path"], "candidate_sha256": e["sha256"]})
    out.sort(key=lambda c: c["cell_id"])
    if len(out) != spec["matrix"]["expected_cells"]:
        raise ValueError(f"independent expand {len(out)} != expected")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--evidence-root", required=True)
    ap.add_argument("--selection", default=None)
    ap.add_argument("--identity", default=None)
    ap.add_argument("--eval-repo", default=os.environ.get("KB_EVAL_REPO"))
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    ev = os.path.abspath(args.evidence_root)
    selection_path = args.selection or os.path.join(ev, "EVIDENCE_SELECTION.json")
    identity_path = args.identity or os.path.join(root, "release", "release_identity.json")
    errors: list[str] = []
    non_finite = 0
    if jsonschema is None:
        errors.append(f"jsonschema unavailable: {_JSONSCHEMA_ERR}")

    def load(path, label):
        nonlocal non_finite
        try:
            return strictjson.load(path)
        except strictjson.StrictJSONError as exc:
            if "non-finite" in str(exc):
                non_finite += 1
            errors.append(f"strict JSON ({label}): {exc}")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"JSON ({label}): {exc}")
        return None

    def check_schema(data, key, label):
        if data is None:
            return
        try:
            schema = strictjson.load(os.path.join(root, SCHEMAS[key]))
            problems = sorted(jsonschema.Draft202012Validator(schema).iter_errors(data),
                              key=lambda e: list(e.path))
            for p in problems[:8]:
                errors.append(f"schema ({label}): {'/'.join(map(str, p.path))}: {p.message[:180]}")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"schema ({label}) unavailable: {exc}")

    for rel in REQUIRED_FILES:
        if not os.path.isfile(os.path.join(root, rel)):
            errors.append(f"required artifact missing: {rel}")
    if not os.path.isfile(selection_path):
        errors.append(f"selection missing: {selection_path}")
    if not os.path.isfile(os.path.join(ev, "EVIDENCE_INDEX.json")):
        errors.append("EVIDENCE_INDEX.json missing")
    if errors:
        print(json.dumps({"ok": False, "errors": errors[:20], "summary": {}}, ensure_ascii=False))
        return 1
    spec = load(os.path.join(root, "release", "release_spec.json"), "spec")
    contract = load(os.path.join(root, "release", "correctness_contract.json"), "contract")
    selected = load(os.path.join(root, "release", "selected_candidates.json"), "selected")
    manifest = load(os.path.join(root, "MANIFEST.json"), "manifest")
    matrix = load(os.path.join(root, "verification", "matrix.json"), "matrix")
    status = load(os.path.join(root, "verification", "status.json"), "status")
    identity = load(identity_path, "identity")
    problem_hashes = load(os.path.join(root, "release", "problem_hashes.json"), "problem_hashes")
    selection = load(selection_path, "selection")
    index = load(os.path.join(ev, "EVIDENCE_INDEX.json"), "index")
    families = load(os.path.join(root, "release", "families.json"), "families")
    coverage = load(os.path.join(root, "verification", "kernel_coverage.json"), "coverage")
    numeric = load(os.path.join(root, "verification", "numeric_report.json"), "numeric")
    audit = load(os.path.join(root, "verification", "static_audit.json"), "audit")
    for key, data, label in (("spec", spec, "spec"), ("selected", selected, "selected"),
                             ("families", families, "families"),
                             ("manifest", manifest, "manifest"), ("matrix", matrix, "matrix"),
                             ("status", status, "status"), ("identity", identity, "identity"),
                             ("problem_hashes", problem_hashes, "problem_hashes"),
                             ("selection", selection, "selection"), ("index", index, "index"),
                             ("coverage", coverage, "coverage"), ("numeric", numeric, "numeric"),
                             ("audit", audit, "audit")):
        check_schema(data, key, label)
    if errors:
        print(json.dumps({"ok": False, "errors": errors[:20], "summary": {}}, ensure_ascii=False))
        return 1
    check_paths = [spec, selected, manifest, matrix, status, identity, selection, index]
    for obj in check_paths:
        text = json.dumps(obj, ensure_ascii=False)
        if "/root/" in text or "/tmp/" in text:
            errors.append("machine path in release/evidence JSON")
    contract_sha = sha256_file(os.path.join(root, "release", "correctness_contract.json"))
    runner_sha = sha256_file(os.path.join(root, "tools", "verify_candidate.py"))
    if identity.get("protocol_version") != PROTOCOL:
        errors.append("identity protocol mismatch")
    for name, data in (("manifest", manifest), ("matrix", matrix), ("status", status)):
        if data.get("protocol_version") != PROTOCOL:
            errors.append(f"{name} protocol mismatch")
        if data.get("kb_commit") != identity.get("kb_commit"):
            errors.append(f"{name} kb_commit mismatch")
    if not args.eval_repo:
        errors.append("--eval-repo is required to verify evaluation dependency hashes")
    else:
        actual_deps = {"runner": runner_sha, "contract": contract_sha,
                       "spec": sha256_file(os.path.join(root, "release", "release_spec.json")),
                       "eval_correctness": sha256_file(os.path.join(args.eval_repo, "src", "kernelbench", "correctness.py")),
                       "eval_musa_extension": sha256_file(os.path.join(args.eval_repo, "src", "kernelbench", "musa_extension.py"))}
        for rel in ("tools/kb_ops_lib.py", "tools/gen_l2_ops.py", "tools/gen_l3.py"):
            actual_deps[rel] = sha256_file(os.path.join(root, rel))
    # selected + manifest
    sel = {(e["level"], e["problem_id"]): e for e in selected.get("selected", [])}
    lib = {(e["level"], e["problem_id"]): e for e in selected.get("library", [])}
    if len(sel) != 250 or len(lib) != 50:
        errors.append(f"selected tasks/library {len(sel)}/{len(lib)} != 250/50")
    for entry in list(sel.values()) + list(lib.values()):
        path = os.path.join(root, entry["path"])
        if not os.path.isfile(path) or sha256_file(path) != entry["sha256"]:
            errors.append(f"selected candidate missing/sha: {entry['path']}")
    family_entries = (families or {}).get("entries", [])
    family_map = {}
    for e in family_entries:
        key = (e.get("level"), e.get("problem_id"))
        if key in family_map:
            errors.append(f"duplicate family entry: {key}")
        family_map[key] = e.get("family")
    expected_family_keys = {(l, p) for l in (1, 2, 3) for p in range(1, (100 if l != 3 else 50) + 1)}
    if set(family_map) != expected_family_keys:
        errors.append("families.json does not cover exactly the 250 positions")
    objects = {o["path"]: o for o in manifest.get("objects", [])}
    if len(objects) != 302:
        errors.append(f"manifest objects {len(objects)} != 302")
    for o in objects.values():
        path = os.path.join(root, o["path"])
        if not os.path.isfile(path) or sha256_file(path) != o["sha256"]:
            errors.append(f"manifest object missing/sha: {o['path']}")
    for c in manifest.get("control", []):
        path = os.path.join(root, c["path"])
        if not os.path.isfile(path) or sha256_file(path) != c["sha256"]:
            errors.append(f"control missing/sha: {c['path']}")
    # evidence index over ALL files except itself
    listed = {f["path"]: f for f in index.get("files", [])}
    actual = []
    for base, dirs, files in os.walk(ev):
        for name in files:
            full = os.path.join(base, name)
            rel = os.path.relpath(full, ev).replace(os.sep, "/")
            if rel == "EVIDENCE_INDEX.json":
                continue
            if os.path.islink(full):
                errors.append(f"symlink in formal evidence: {rel}")
                continue
            if not os.path.isfile(full):
                errors.append(f"non-regular formal object: {rel}")
                continue
            real = os.path.realpath(full)
            if os.path.commonpath([real, os.path.realpath(ev)]) != os.path.realpath(ev):
                errors.append(f"formal path escapes root: {rel}")
                continue
            actual.append(rel)
    actual = sorted(actual)
    if sorted(listed) != actual:
        errors.append(f"index coverage mismatch: listed={len(listed)} actual={len(actual)}")
    for rel in actual:
        if rel not in listed:
            continue
        full = os.path.join(ev, rel)
        if os.path.getsize(full) != listed[rel]["bytes"] or sha256_file(full) != listed[rel]["sha256"]:
            errors.append(f"indexed object mismatch: {rel}")
        if rel.endswith(".json"):
            rec = load(full, f"formal JSON {rel}")
            if rec is not None and rel.endswith("record.json"):
                check_schema(rec, "evidence", f"record {rel}")
    # independent matrix expansion
    try:
        required = independent_expand(spec, selected)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"independent expansion failed: {exc}")
        required = []
    req_ids = [c["cell_id"] for c in required]
    cells = matrix.get("cells", [])
    got_ids = [c["cell_id"] for c in cells]
    if len(got_ids) != len(set(got_ids)):
        errors.append("duplicate matrix cell_id")
    if set(got_ids) != set(req_ids):
        errors.append(f"matrix set mismatch: missing={[c for c in req_ids if c not in set(got_ids)][:3]} "
                      f"extra={[c for c in got_ids if c not in set(req_ids)][:3]}")
    if len(cells) != spec["matrix"]["expected_cells"]:
        errors.append("matrix cell count != expected_cells")
    # selection paths + records
    entries = {e["cell_id"]: e for e in selection.get("cells", [])}
    if set(entries) != set(req_ids):
        errors.append(f"selection coverage mismatch {len(entries)} vs {len(req_ids)}")
    run_ids = [e["run_id"] for e in selection.get("cells", [])]
    if len(run_ids) != len(set(run_ids)):
        errors.append("duplicate run_id in selection")
    records = {}
    for cid, e in entries.items():
        rel = e.get("record_path")
        if not safe_rel(rel) or not rel.startswith("runs/") or not rel.endswith("/record.json"):
            errors.append(f"unsafe record_path: {cid}: {rel}")
            continue
        parts = rel.split("/")
        if len(parts) != 3 or parts[1] != e.get("run_id"):
            errors.append(f"run_id/path mismatch: {cid}")
        full = os.path.join(ev, rel)
        if not os.path.isfile(full) or sha256_file(full) != e.get("record_sha256"):
            errors.append(f"record missing/sha: {rel}")
            continue
        rec = load(full, f"record {cid}")
        if rec is None:
            continue
        records[cid] = rec
        check_schema(rec, "evidence", f"record {cid}")
        if rec.get("run_id") != e.get("run_id"):
            errors.append(f"record run_id mismatch: {cid}")
        if rec.get("formal") is not True:
            errors.append(f"non-formal selected record: {cid}")
        if rec.get("dirty", {}).get("kb") or rec.get("dirty", {}).get("eval"):
            errors.append(f"dirty selected record: {cid}")
        if rec.get("evidence_code_commit") != identity.get("kb_commit"):
            errors.append(f"evidence commit mismatch: {cid}")
    # every formal record (selected or not) must be selected, schema-valid and identity/semantic valid
    selected_run_ids = {e["run_id"] for e in selection.get("cells", [])}
    for base_dir, _dirs, files in os.walk(os.path.join(ev, "runs")):
        for name in files:
            if name != "record.json":
                continue
            full = os.path.join(base_dir, name)
            rec = load(full, f"formal record {os.path.basename(base_dir)}")
            if rec is None:
                continue
            check_schema(rec, "evidence", f"record {os.path.basename(base_dir)}")
            if rec.get("run_id") not in selected_run_ids:
                errors.append(f"unselected record in formal root: {rec.get('run_id')}")
                continue
            cell = next((c for c in required if c["cell_id"] == next(
                (e["cell_id"] for e in selection.get("cells", []) if e["run_id"] == rec.get("run_id")), None)), None)
            err = _output_meta_error(rec) or _semantic_error(rec) or _record_identity_error(
                rec, cell, identity, problem_hashes, objects, ev)
            if err:
                errors.append(f"record {rec.get('run_id')}: {err}")
    # per-cell full cross-check + semantic pass
    for c in cells:
        cid = c["cell_id"]
        rec = records.get(cid)
        if rec is None:
            continue
        for field in ("level", "problem_id", "arm", "seed", "input_transform", "reference"):
            if c.get(field) != rec.get(field):
                errors.append(f"field {field} mismatch: {cid}")
        if c.get("run_id") != rec.get("run_id"):
            errors.append(f"run_id mismatch: {cid}")
        if c.get("status") != rec.get("result"):
            errors.append(f"matrix status != result: {cid}")
        obj = objects.get(c.get("candidate_path"))
        if c.get("object_type") is None or obj is None or c.get("object_type") != obj.get("object_type"):
            errors.append(f"matrix object_type mismatch: {cid}")
        for field in ("candidate_sha256", "runner_sha256", "contract_sha256",
                      "evidence_code_commit", "device_instance_id", "snapshot_id"):
            if c.get(field) != rec.get(field):
                errors.append(f"matrix {field} mismatch: {cid}")
        if rec.get("runner_sha256") != runner_sha:
            errors.append(f"runner hash mismatch: {cid}")
        if rec.get("contract_sha256") != contract_sha:
            errors.append(f"contract hash mismatch: {cid}")
        if rec.get("device_instance_id") != identity.get("device_instance_id"):
            errors.append(f"device mismatch: {cid}")
        if rec.get("snapshot_id") != identity.get("snapshot_id"):
            errors.append(f"snapshot mismatch: {cid}")
        tol = rec.get("tolerance") or {}
        if (tol.get("atol") != contract["tolerance"]["atol"]
                or tol.get("rtol") != contract["tolerance"]["rtol"]
                or tol.get("contract_sha256") != contract_sha):
            errors.append(f"tolerance identity mismatch: {cid}")
        deps = rec.get("dependency_hashes") or {}
        if args.eval_repo:
            for key in REQUIRED_DEPS:
                if deps.get(key) != actual_deps.get(key):
                    errors.append(f"dependency mismatch {key}: {cid}")
            if not any(k.startswith("torchada/") for k in deps):
                errors.append(f"torchada dependency missing: {cid}")
        expected_problem = problem_hashes["problems"].get(f"{c['level']}/{c['problem_id']}")
        if expected_problem is None or rec.get("problem_sha256") != expected_problem["sha256"]:
            errors.append(f"problem hash mismatch: {cid}")
        if rec.get("result") in (PASS, PARITY_PASS):
            if not (rec.get("dtype_match") is True and rec.get("shape_match") is True
                    and rec.get("structure_match") is True and rec.get("count_match") is True
                    and rec.get("allclose") is True and (rec.get("output_count") or 0) > 0):
                errors.append(f"pass without raw gates: {cid}")
            max_abs = rec.get("max_abs_diff")
            if not isinstance(max_abs, (int, float)) or max_abs != max_abs:
                errors.append(f"pass without finite max_abs: {cid}")
            if any(int(v) != 0 for v in (rec.get("nan_counts") or {}).values()):
                errors.append(f"pass with NaN: {cid}")
            if any(int(v) != 0 for v in (rec.get("inf_counts") or {}).values()):
                errors.append(f"pass with Inf: {cid}")
    # status determinism
    derived = {"cells": len(cells), "tasks": len(sel), "library_baselines": len(lib),
               "candidate_files": 302}
    for st in STATUSES:
        derived[st] = sum(1 for c in cells if c["status"] == st)
    for key, value in derived.items():
        if key in status.get("counts", {}) and status["counts"][key] != value:
            errors.append(f"status count mismatch: {key}")
    derived_rows = [{k: c[k] for k in ("cell_id", "level", "problem_id", "arm", "seed",
                                       "input_transform", "reference", "status", "run_id",
                                       "candidate_sha256", "runner_sha256", "contract_sha256",
                                       "evidence_code_commit", "device_instance_id",
                                       "snapshot_id", "dtype_match", "shape_match",
                                       "structure_match", "count_match", "allclose",
                                       "output_count", "max_abs_diff", "tolerance",
                                       "record_path", "record_sha256", "worst_error", "error")}
                   for c in cells]
    if status.get("by_cell") != derived_rows:
        errors.append("status.by_cell differs from matrix-derived rows")
    # coverage binding
    cov_rows = (coverage or {}).get("candidates", [])
    expected_cov = {p for p, o in objects.items() if o["level"] in (2, 3) and o["object_type"] == "primary_candidate"}
    if len(cov_rows) != 150:
        errors.append(f"coverage rows {len(cov_rows)} != 150")
    cov_paths = {r.get("path") for r in cov_rows}
    if cov_paths != expected_cov:
        errors.append("coverage path set != 150 primary L2/L3 candidates")
    counts = {"kernel": 0, "port": 0, "failed": 0}
    cov_run_ids = [r.get("run_id") for r in cov_rows]
    if any(not isinstance(x, str) or not x for x in cov_run_ids):
        errors.append("coverage has empty run_id")
    if len(cov_run_ids) != len(set(cov_run_ids)):
        errors.append("coverage has duplicate run_id")
    for r in cov_rows:
        expected_cell = f"{r.get('level')}-{int(str(r.get('path')).split('problem_')[1][:3]):03d}-primary-s0-none-cpu_fp32"
        if r.get("correctness_cell_id") != expected_cell:
            errors.append(f"coverage correctness_cell_id mismatch: {r.get('path')}")
        elif expected_cell not in set(req_ids):
            errors.append(f"coverage correctness_cell_id not in matrix: {r.get('path')}")
        obj = objects.get(r.get("path"))
        if obj is None or obj["sha256"] != r.get("sha256"):
            errors.append(f"coverage candidate sha: {r.get('path')}")
        if not r.get("ok"):
            errors.append(f"coverage execution failed: {r.get('path')}")
            counts["failed"] += 1
        elif r.get("runtime_arm") == "kernel":
            if not r.get("total"):
                errors.append(f"coverage kernel without calls: {r.get('path')}")
            counts["kernel"] += 1
        elif r.get("runtime_arm") == "port":
            if r.get("total"):
                errors.append(f"coverage port with calls: {r.get('path')}")
            counts["port"] += 1
        else:
            errors.append(f"coverage bad arm: {r.get('path')}")
    if coverage is not None:
        for key, value in counts.items():
            if (coverage.get("counts") or {}).get(key) != value:
                errors.append(f"coverage count mismatch: {key}")
        if coverage.get("protocol_version") != PROTOCOL:
            errors.append("coverage protocol mismatch")
        if coverage.get("tool_sha256") != sha256_file(os.path.join(root, "tools", "runtime_kernel_coverage.py")):
            errors.append("coverage tool hash mismatch")
        if coverage.get("kb_commit") != identity.get("kb_commit"):
            errors.append("coverage kb commit mismatch")
        if coverage.get("device_instance_id") != identity.get("device_instance_id"):
            errors.append("coverage device mismatch")
        if coverage.get("snapshot_id") != identity.get("snapshot_id"):
            errors.append("coverage snapshot mismatch")
    # numeric report binding
    if numeric is not None:
        if numeric.get("contract_sha256") != contract_sha:
            errors.append("numeric contract_sha256 mismatch")
        source = set(numeric.get("source_run_ids", []))
        if source != {e["run_id"] for e in selection.get("cells", [])}:
            errors.append("numeric source_run_ids != selected run ids")
        levels = numeric.get("levels") or {}
        for level in ("1", "2", "3"):
            expected_n = sum(1 for c in cells if c["level"] == int(level))
            if (levels.get(level) or {}).get("records") != expected_n:
                errors.append(f"numeric level {level} denominator mismatch")
        fam_expected = {}
        for level in (1, 2, 3):
            for name in set(family_map.values()):
                fam_expected.setdefault(str(level), {})[name] = {
                    "records": 0, "pass": 0, "mismatch": 0, "parity_pass": 0, "blocked": 0}
        for c in cells:
            fam = family_map.get((c["level"], c["problem_id"]))
            bucket = fam_expected[str(c["level"])].get(fam)
            if bucket is None:
                errors.append(f"unknown family for cell {c['cell_id']}")
                continue
            bucket["records"] += 1
            if c["status"] == "candidate_correctness_pass":
                bucket["pass"] += 1
            elif c["status"] == "candidate_correctness_mismatch":
                bucket["mismatch"] += 1
            elif c["status"] == "same_device_parity_pass":
                bucket["parity_pass"] += 1
            else:
                bucket["blocked"] += 1
        if numeric.get("families") != fam_expected:
            errors.append("numeric families stats mismatch")
        failed_ids = {r.get("cell_id") for r in numeric.get("failed_records", [])}
        expected_failed = {c["cell_id"] for c in cells
                           if c["status"] not in (PASS, PARITY_PASS)}
        if failed_ids != expected_failed:
            errors.append("numeric failed_records != matrix failures")
    # static audit binding
    if audit is not None:
        audit_objects = {o.get("path") for o in audit.get("objects", [])}
        if audit_objects != set(objects):
            errors.append("static audit objects != manifest objects")
        if audit.get("syntax_bad") != 0:
            errors.append("static audit syntax_bad != 0")
    for base_dir, _dirs, files in os.walk(os.path.join(ev, "batches")):
        for name in files:
            if name == "batch.json":
                batch = load(os.path.join(base_dir, name), "batch")
                if batch is not None:
                    check_schema(batch, "batch", f"batch {os.path.basename(base_dir)}")
    summary = {
        "required_cells": len(req_ids),
        "present_cells": len(cells),
        "schema_validated": True,
        "evidence_hashes_verified": len(records),
        "selected_run_ids": len(run_ids),
        "non_finite_evidence": non_finite,
        "legacy_selected": 0,
        "coverage_errors": counts["failed"],
    }
    ok = not errors
    print(json.dumps({"ok": ok, "errors": errors[:30], "summary": summary},
                     ensure_ascii=False, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
