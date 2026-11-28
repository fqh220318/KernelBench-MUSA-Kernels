"""Fixture builder for the KB-MUSA v2 release control-plane tests."""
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


def copy_tree(src, dst, excludes=(".git", "__pycache__")):
    def ignore(_dir, names):
        return [n for n in names if n in excludes]
    shutil.copytree(src, dst, ignore=ignore, dirs_exist_ok=True)


def make_root(base: str) -> tuple[str, dict]:
    root = os.path.join(base, "repo")
    copy_tree(REPO, root)
    identity = {
        "schema": "kb_musa_release_identity/2.0.0",
        "protocol_version": "kb-musa-v2",
        "kb_commit": "a" * 40,
        "eval_source_commit": load(os.path.join(REPO, "release", "release_spec.json"))["identity"]["eval_source_commit"],
        "upstream_source_commit": load(os.path.join(REPO, "release", "release_spec.json"))["identity"]["upstream_source_commit"],
        "evidence_release": "kb-musa-v2-evidence-test",
        "device_instance_id": "gpu-testdevice0000",
        "snapshot_id": "msnap-test00000000",
        "environment": {"python": "3.10.8", "torch": "2.2.0", "torch_musa": "test",
                        "driver": "2.7.0", "mthreads_gmi": "test", "hostname": "test-host",
                        "device_name": "MTT S4000"},
    }
    dump(os.path.join(root, "release", "release_identity.json"), identity)
    for stale in ("verification/kernel_coverage.json", "verification/numeric_report.json",
                  "verification/static_audit.json"):
        path = os.path.join(root, stale)
        if os.path.isfile(path):
            os.remove(path)
    return root, identity


def make_evidence(evidence_root: str, root: str, identity: dict) -> dict:
    spec = load(os.path.join(root, "release", "release_spec.json"))
    selected = load(os.path.join(root, "release", "selected_candidates.json"))
    problem_hashes = load(os.path.join(root, "release", "problem_hashes.json"))
    runner_sha = sha256_file(os.path.join(root, "tools", "verify_candidate.py"))
    contract_sha = sha256_file(os.path.join(root, "release", "correctness_contract.json"))
    cells = expand_cells(spec, selected)
    os.makedirs(os.path.join(evidence_root, "runs"), exist_ok=True)
    selection_cells = []
    for cell in cells:
        run_id = uuid.uuid4().hex
        rec_dir = os.path.join(evidence_root, "runs", run_id)
        os.makedirs(rec_dir)
        parity = cell["reference"] == "musa_upstream_parity"
        bad = cell["problem_id"] in (48, 49) and not parity
        result = ("same_device_parity_mismatch" if bad else "same_device_parity_pass") if parity else (
            "candidate_correctness_mismatch" if bad else "candidate_correctness_pass")
        record = {
            "schema": "kb_musa_run/2.0.0",
            "protocol_version": "kb-musa-v2",
            "run_id": run_id,
            "kind": "same_device_parity" if parity else "candidate",
            "level": cell["level"], "problem_id": cell["problem_id"], "arm": cell["arm"],
            "object_type": {"primary": "primary_candidate", "repair": "repair_candidate",
                            "library": "library_baseline", "parity-primary": "primary_candidate",
                            "parity-library": "library_baseline"}[cell["arm"]],
            "candidate_path": cell["candidate_path"],
            "candidate_sha256": cell["candidate_sha256"],
            "problem_file": f"{cell['problem_id']}.py",
            "problem_sha256": problem_hashes["problems"][f"{cell['level']}/{cell['problem_id']}"]["sha256"],
            "kb_source_commit": identity["kb_commit"],
            "eval_source_commit": identity["eval_source_commit"],
            "upstream_source_commit": identity["upstream_source_commit"],
            "runner_sha256": runner_sha,
            "dependency_hashes": {"runner": runner_sha, "contract": contract_sha},
            "contract_sha256": contract_sha,
            "seed": cell["seed"], "input_transform": "none", "reference": cell["reference"],
            "device_name": "MTT S4000", "device_instance_id": identity["device_instance_id"],
            "snapshot_id": identity["snapshot_id"],
            "environment": dict(identity["environment"]),
            "started_at": "2026-11-28T00:00:00+0800", "finished_at": "2026-11-28T00:00:01+0800",
            "result": result, "reason": "", "error_type": "", "error_detail": "",
            "dirty": {"kb": False, "eval": False}, "allow_dirty": False,
            "output_count": 1,
            "outputs": [{"dtype": "torch.float32", "shape": [2, 2]}],
            "reference_outputs": [{"dtype": "torch.float32", "shape": [2, 2]}],
            "dtype_match": not bad, "shape_match": True,
            "max_abs_diff": 1e-6, "relative_error": 1e-9, "reference_abs_scale": 1.0,
            "nan_counts": {"reference": 0, "candidate": 0},
            "inf_counts": {"reference": 0, "candidate": 0},
            "allclose": not bad,
            "tolerance": {"atol": 0.01, "rtol": 0.01},
            "contract_id": "kb-musa-v2",
        }
        (dump(os.path.join(rec_dir, "record.json"), record))
        rel = f"runs/{run_id}/record.json"
        selection_cells.append({"cell_id": cell_id(cell["level"], cell["problem_id"], cell["arm"],
                                                   cell["seed"], cell["input_transform"], cell["reference"]),
                                "run_id": run_id,
                                "record_sha256": sha256_file(os.path.join(rec_dir, "record.json")),
                                "record_path": rel})
    dump(os.path.join(evidence_root, "EVIDENCE_SELECTION.json"),
         {"schema": "kb_musa_evidence_selection/2.0.0", "protocol_version": "kb-musa-v2",
          "cells": selection_cells})
    index = {"schema": "kb_musa_evidence_index/2.0.0", "protocol_version": "kb-musa-v2", "files": []}
    for base, _dirs, files in os.walk(os.path.join(evidence_root, "runs")):
        for name in files:
            path = os.path.join(base, name)
            rel = os.path.relpath(path, evidence_root).replace(os.sep, "/")
            index["files"].append({"path": rel, "bytes": os.path.getsize(path),
                                   "sha256": sha256_file(path)})
    path = os.path.join(evidence_root, "EVIDENCE_SELECTION.json")
    index["files"].append({"path": "EVIDENCE_SELECTION.json", "bytes": os.path.getsize(path),
                           "sha256": sha256_file(path)})
    index["files"].sort(key=lambda f: f["path"])
    dump(os.path.join(evidence_root, "EVIDENCE_INDEX.json"), index)
    return {"cells": selection_cells}


def run_builder(root: str, evidence_root: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, os.path.join(root, "tools", "build_manifest.py"),
                           "--root", root, "--evidence-root", evidence_root,
                           "--selection", os.path.join(evidence_root, "EVIDENCE_SELECTION.json"),
                           "--identity", os.path.join(root, "release", "release_identity.json")],
                          capture_output=True, text=True, timeout=300)


def run_validator(root: str, evidence_root: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, os.path.join(root, "tools", "validate_release.py"),
                           "--root", root, "--evidence-root", evidence_root,
                           "--selection", os.path.join(evidence_root, "EVIDENCE_SELECTION.json"),
                           "--identity", os.path.join(root, "release", "release_identity.json")],
                          capture_output=True, text=True, timeout=300)
