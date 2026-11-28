"""Fixture builder for the KB-MUSA v3 control-plane tests.

Builds a complete valid release (records, selection, index, coverage, numeric,
static audit) in a temporary directory, with a synthetic evaluation repo whose
two dependency files are hashed into every record.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tools"))
from cellid import cell_id, expand_cells  # noqa: E402

PROTOCOL = "kb-musa-v4"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def dump(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1, allow_nan=False)
        fh.write("\n")


def copy_tree(src, dst):
    def ignore(_dir, names):
        return [n for n in names if n in (".git", "__pycache__")]
    shutil.copytree(src, dst, ignore=ignore, dirs_exist_ok=True)


def make_fixture(base: str) -> dict:
    root = os.path.join(base, "repo")
    copy_tree(REPO, root)
    eval_repo = os.path.join(base, "eval")
    os.makedirs(os.path.join(eval_repo, "src", "kernelbench"), exist_ok=True)
    with open(os.path.join(eval_repo, "src", "kernelbench", "correctness.py"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write("# fixture correctness helper\n")
    with open(os.path.join(eval_repo, "src", "kernelbench", "musa_extension.py"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write("# fixture musa extension loader\n")
    spec = load(os.path.join(root, "release", "release_spec.json"))
    contract = load(os.path.join(root, "release", "correctness_contract.json"))
    spec["schema"] = "kb_musa_release_spec/4.0.0"
    spec["release"] = "v3-fixture"
    spec["protocol_version"] = PROTOCOL
    spec["identity"]["evidence_release"] = "kb-musa-v3-evidence-fixture"
    dump(os.path.join(root, "release", "release_spec.json"), spec)
    contract["schema"] = "kb_musa_correctness_contract/4.0.0"
    contract["protocol_version"] = PROTOCOL
    contract["release"] = "v3-fixture"
    dump(os.path.join(root, "release", "correctness_contract.json"), contract)
    identity = {
        "schema": "kb_musa_release_identity/4.0.0",
        "protocol_version": PROTOCOL,
        "kb_commit": "a" * 40,
        "eval_source_commit": spec["identity"]["eval_source_commit"],
        "upstream_source_commit": spec["identity"]["upstream_source_commit"],
        "evidence_release": spec["identity"]["evidence_release"],
        "device_instance_id": "gpu-fixture000000000",
        "snapshot_id": "msnap-fixture00000000",
        "environment": {"python": "3.10.8", "torch": "2.2.0", "torch_musa": "fixture",
                        "driver": "2.7.0", "mthreads_gmi": "fixture", "hostname": "fixture-host",
                        "device_name": "MTT S4000"},
    }
    dump(os.path.join(root, "release", "release_identity.json"), identity)
    selected = load(os.path.join(root, "release", "selected_candidates.json"))
    selected["schema"] = "kb_musa_selected/4.0.0"
    selected["release"] = "v3-fixture"
    dump(os.path.join(root, "release", "selected_candidates.json"), selected)
    problem_hashes = load(os.path.join(root, "release", "problem_hashes.json"))
    problem_hashes["schema"] = "kb_musa_problem_hashes/4.0.0"
    dump(os.path.join(root, "release", "problem_hashes.json"), problem_hashes)
    for stale in ("verification/kernel_coverage.json", "verification/numeric_report.json",
                  "verification/static_audit.json", "verification/matrix.json",
                  "verification/status.json", "MANIFEST.json"):
        path = os.path.join(root, stale)
        if os.path.isfile(path):
            os.remove(path)

    ev = os.path.join(base, "evidence")
    os.makedirs(os.path.join(ev, "runs"), exist_ok=True)
    contract_sha = sha256_file(os.path.join(root, "release", "correctness_contract.json"))
    runner_sha = sha256_file(os.path.join(root, "tools", "verify_candidate.py"))
    spec_sha = sha256_file(os.path.join(root, "release", "release_spec.json"))
    deps = {
        "runner": runner_sha,
        "contract": contract_sha,
        "spec": spec_sha,
        "eval_correctness": sha256_file(os.path.join(eval_repo, "src", "kernelbench", "correctness.py")),
        "eval_musa_extension": sha256_file(os.path.join(eval_repo, "src", "kernelbench", "musa_extension.py")),
        "torchada/__init__.py": hashlib.sha256(b"fixture-torchada").hexdigest(),
    }
    for rel in ("tools/kb_ops_lib.py", "tools/gen_l2_ops.py", "tools/gen_l3.py"):
        deps[rel] = sha256_file(os.path.join(root, rel))
    cells = expand_cells(spec, selected)
    selection_cells = []
    run_by_cell = {}
    for cell in cells:
        run_id = uuid.uuid4().hex
        parity = cell["reference"] == "musa_upstream_parity"
        bad = cell["level"] == 3 and cell["problem_id"] in (48, 49) and not parity
        result = ("same_device_parity_mismatch" if bad else "same_device_parity_pass") if parity else (
            "candidate_correctness_mismatch" if bad else "candidate_correctness_pass")
        rec = {
            "schema": "kb_musa_run/4.0.0",
            "protocol_version": PROTOCOL,
            "run_id": run_id,
            "kind": "same_device_parity" if parity else "candidate",
            "level": cell["level"], "problem_id": cell["problem_id"], "arm": cell["arm"],
            "object_type": {"primary": "primary_candidate", "repair": "repair_candidate",
                            "library": "library_baseline", "parity-primary": "primary_candidate",
                            "parity-library": "library_baseline"}[cell["arm"]],
            "candidate_path": cell["candidate_path"],
            "candidate_sha256": cell["candidate_sha256"],
            "problem_file": os.path.basename(problem_hashes["problems"][f"{cell['level']}/{cell['problem_id']}"]["file"]),
            "problem_sha256": problem_hashes["problems"][f"{cell['level']}/{cell['problem_id']}"]["sha256"],
            "evidence_code_commit": identity["kb_commit"],
            "eval_source_commit": identity["eval_source_commit"],
            "upstream_source_commit": identity["upstream_source_commit"],
            "formal": True,
            "comparison_mode": "float_tolerance",
            "mismatch_count": 0,
            "first_diff": None,
            "batch_id": "batch-fixture",
            "runner_sha256": runner_sha,
            "dependency_hashes": deps,
            "contract_sha256": contract_sha,
            "seed": cell["seed"], "input_transform": "none", "reference": cell["reference"],
            "device_name": "MTT S4000", "device_instance_id": identity["device_instance_id"],
            "snapshot_id": identity["snapshot_id"],
            "environment": dict(identity["environment"]),
            "started_at": "2026-11-28T00:00:00+0800", "finished_at": "2026-11-28T00:00:01+0800",
            "result": result, "reason": "", "error_type": "", "error_detail": "",
            "dirty": {"kb": False, "eval": False}, "allow_dirty": False,
            "output_count": 1,
            "output_structure": "tensor", "reference_output_structure": "tensor",
            "outputs": [{"dtype": "torch.float32", "shape": [2, 2]}],
            "reference_outputs": [{"dtype": "torch.float32", "shape": [2, 2]}],
            "raw_dtypes": ["torch.float32"], "reference_raw_dtypes": ["torch.float32"],
            "dtype_conversion": "float() applied after raw dtype/shape gates",
            "structure_match": True, "count_match": True,
            "dtype_match": not bad, "shape_match": True, "allclose": not bad,
            "max_abs_diff": 1e-6, "relative_error": 1e-9, "reference_abs_scale": 1.0,
            "nan_counts": {"reference": 0, "candidate": 0},
            "inf_counts": {"reference": 0, "candidate": 0},
            "tolerance": {"atol": contract["tolerance"]["atol"],
                          "rtol": contract["tolerance"]["rtol"],
                          "contract_sha256": contract_sha},
            "worst_error": {"output_index": 0, "flat_index": 0, "reference_value": 1.0,
                            "candidate_value": 1.0, "abs_diff": 0.0,
                            "local_reference_abs": 1.0, "tolerance": 0.02,
                            "min_tolerance_margin": 0.02},
            "contract_id": PROTOCOL,
            "device_mode": "musa",
        }
        rec_dir = os.path.join(ev, "runs", run_id)
        os.makedirs(rec_dir)
        dump(os.path.join(rec_dir, "record.json"), rec)
        dump(os.path.join(rec_dir, ".child.json"), {"ok": True, "result": result})
        open(os.path.join(rec_dir, ".child.out"), "w", encoding="utf-8").write("")
        open(os.path.join(rec_dir, ".child.err"), "w", encoding="utf-8").write("")
        rel = f"runs/{run_id}/record.json"
        selection_cells.append({"cell_id": cell["cell_id"], "run_id": run_id,
                                "record_sha256": sha256_file(os.path.join(ev, rel)),
                                "record_path": rel})
        run_by_cell[cell["cell_id"]] = (run_id, rel)
    dump(os.path.join(ev, "EVIDENCE_SELECTION.json"),
         {"schema": "kb_musa_evidence_selection/4.0.0", "protocol_version": PROTOCOL,
          "cells": selection_cells})
    batch_dir = os.path.join(ev, "batches", "batch-fixture")
    os.makedirs(batch_dir, exist_ok=True)
    open(os.path.join(batch_dir, "stdout.log"), "w", encoding="utf-8").write("")
    open(os.path.join(batch_dir, "stderr.log"), "w", encoding="utf-8").write("")
    dump(os.path.join(batch_dir, "batch.json"), {
        "schema": "kb_musa_batch/4.0.0", "protocol_version": PROTOCOL,
        "batch_id": "batch-fixture", "command": ["fixture"], "cwd": "fixture",
        "env_id": "fixture", "run_ids": [c["run_id"] for c in selection_cells],
        "exit_code": 0, "started_at": "2026-11-28T00:00:00+0800",
        "finished_at": "2026-11-28T00:00:01+0800",
        "stdout_path": "batches/batch-fixture/stdout.log",
        "stderr_path": "batches/batch-fixture/stderr.log",
        "stdout_sha256": hashlib.sha256(b"").hexdigest(),
        "stderr_sha256": hashlib.sha256(b"").hexdigest(),
        "git_status": {}, "gpu_state": {}, "process_state": {}})
    families = []
    for level, total in ((1, 100), (2, 100), (3, 50)):
        for pid in range(1, total + 1):
            families.append({"level": level, "problem_id": pid,
                             "family": "elementwise" if level != 2 else "convolution"})
    dump(os.path.join(root, "release", "families.json"),
         {"schema": "kb_musa_families/4.0.0", "protocol_version": PROTOCOL,
          "entries": families})
    index = {"schema": "kb_musa_evidence_index/4.0.0", "protocol_version": PROTOCOL, "files": []}
    for base_dir, _dirs, files in os.walk(ev):
        for name in files:
            path = os.path.join(base_dir, name)
            rel = os.path.relpath(path, ev).replace(os.sep, "/")
            if rel == "EVIDENCE_INDEX.json":
                continue
            index["files"].append({"path": rel, "bytes": os.path.getsize(path),
                                   "sha256": sha256_file(path)})
    index["files"].sort(key=lambda f: f["path"])
    dump(os.path.join(ev, "EVIDENCE_INDEX.json"), index)
    write_reports(root, selected, cells, run_by_cell, spec)
    return {"root": root, "evidence": ev, "eval_repo": eval_repo, "identity": identity,
            "spec": spec, "contract": contract, "selected": selected, "cells": cells}


def write_reports(root, selected, cells, run_by_cell, spec):
    contract_sha = sha256_file(os.path.join(root, "release", "correctness_contract.json"))
    objects = []
    for group, level, otype in (("level1", 1, "primary_candidate"), ("level2", 2, "primary_candidate"),
                                 ("level3", 3, "primary_candidate"), ("solutions/level1", 1, "repair_candidate"),
                                 ("solutions/l3_library", 3, "library_baseline")):
        for path in sorted(__import__("glob").glob(os.path.join(root, group, "problem_*", "model_new.py"))):
            rel = os.path.relpath(path, root).replace(os.sep, "/")
            objects.append({"path": rel, "level": level, "object_type": otype,
                            "sha256": sha256_file(path), "syntax_ok": True})
    audit = {"schema": "kb_musa_static_audit/4.0.0", "protocol_version": PROTOCOL,
             "objects": objects, "syntax_bad": 0, "protocol": PROTOCOL}
    dump(os.path.join(root, "verification", "static_audit.json"), audit)
    cov_rows = []
    n = 0
    for o in objects:
        if o["level"] in (2, 3) and o["object_type"] == "primary_candidate":
            n += 1
            cid = cell_id(o["level"], int(o["path"].split("problem_")[1][:3]), "primary", 0,
                          "none", "cpu_fp32")
            run_id = run_by_cell.get(cid, ("missing", ""))[0]
            arm = "kernel" if n <= 50 or n <= 139 else "port"
            cov_rows.append({"path": o["path"], "level": o["level"], "arm": "primary",
                             "sha256": o["sha256"], "run_id": run_id, "ok": True,
                             "runtime_arm": arm, "total": 1 if arm == "kernel" else 0,
                             "correctness_cell_id": cid})
    kernel = sum(1 for r in cov_rows if r["runtime_arm"] == "kernel")
    port = sum(1 for r in cov_rows if r["runtime_arm"] == "port")
    dump(os.path.join(root, "verification", "kernel_coverage.json"),
         {"schema": "kb_musa_kernel_coverage/4.0.0", "protocol_version": PROTOCOL,
          "tool_sha256": sha256_file(os.path.join(root, "tools", "runtime_kernel_coverage.py")),
          "kb_commit": "a" * 40, "eval_source_commit": spec["identity"]["eval_source_commit"],
          "device_instance_id": "gpu-fixture000000000", "snapshot_id": "msnap-fixture00000000",
          "counts": {"total": len(cov_rows), "kernel": kernel, "port": port, "failed": 0},
          "candidates": cov_rows})
    failed_ids = [c["cell_id"] for c in cells if c["level"] == 3
                  and c["problem_id"] in (48, 49) and c["reference"] == "cpu_fp32"]
    levels = {}
    for level in (1, 2, 3):
        rows = [c for c in cells if c["level"] == level]
        levels[str(level)] = {"records": len(rows),
                              "pass": sum(1 for c in rows if c["cell_id"] not in failed_ids
                                          and c["reference"] == "cpu_fp32"),
                              "mismatch": sum(1 for c in rows if c["cell_id"] in failed_ids),
                              "parity_pass": sum(1 for c in rows if c["reference"] == "musa_upstream_parity"),
                              "blocked": 0}
    families = {}
    for level in (1, 2, 3):
        names = ["elementwise", "convolution"]
        families[str(level)] = {name: {"records": 0, "pass": 0, "mismatch": 0,
                                        "parity_pass": 0, "blocked": 0} for name in names}
        for c in cells:
            if c["level"] != level:
                continue
            fam = "elementwise" if level != 2 else "convolution"
            families[str(level)][fam]["records"] += 1
            if c["cell_id"] in failed_ids:
                families[str(level)][fam]["mismatch"] += 1
            elif c["reference"] == "musa_upstream_parity":
                families[str(level)][fam]["parity_pass"] += 1
            else:
                families[str(level)][fam]["pass"] += 1
    numeric = {"schema": "kb_musa_numeric_report/4.0.0", "protocol_version": PROTOCOL,
               "source_run_ids": sorted(v[0] for v in run_by_cell.values()),
               "levels": levels, "families": families, "contract_sha256": contract_sha,
               "large_abs_errors": [],
               "failed_records": [{"cell_id": cid, "result": "candidate_correctness_mismatch",
                                   "reason": "fixture expected mismatch"} for cid in failed_ids]}
    dump(os.path.join(root, "verification", "numeric_report.json"), numeric)


def run_builder(fx):
    return subprocess.run([sys.executable, os.path.join(fx["root"], "tools", "build_manifest.py"),
                           "--root", fx["root"], "--evidence-root", fx["evidence"],
                           "--selection", os.path.join(fx["evidence"], "EVIDENCE_SELECTION.json"),
                           "--identity", os.path.join(fx["root"], "release", "release_identity.json"),
                           "--eval-repo", fx["eval_repo"]],
                          capture_output=True, text=True, timeout=300)


def run_validator(fx):
    return subprocess.run([sys.executable, os.path.join(fx["root"], "tools", "validate_release.py"),
                           "--root", fx["root"], "--evidence-root", fx["evidence"],
                           "--selection", os.path.join(fx["evidence"], "EVIDENCE_SELECTION.json"),
                           "--identity", os.path.join(fx["root"], "release", "release_identity.json"),
                           "--eval-repo", fx["eval_repo"]],
                          capture_output=True, text=True, timeout=300)
