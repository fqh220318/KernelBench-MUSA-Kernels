import hashlib
import json
import os
import shutil
import tempfile
import unittest

import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import validate_release as vr  # noqa: E402

DEV = "gpu-0000000000000000"
SNAP = "musa-snapshot"
RUNNER = "a" * 64


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def write(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if isinstance(payload, str):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(payload)
    else:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=1)


class Fixture:
    def __init__(self):
        self.root = tempfile.mkdtemp(prefix="kb-validate-")
        self.evidence = os.path.join(self.root, "evidence")
        os.makedirs(self.evidence, exist_ok=True)
        cand = "import torch\n"
        cand2 = "import torch\n# lib\n"
        write(os.path.join(self.root, "level2", "problem_001", "model_new.py"), cand)
        write(os.path.join(self.root, "solutions", "l3_library", "problem_001", "model_new.py"), cand2)
        write(os.path.join(self.root, "tools", "verify_candidate.py"), "runner\n")
        self.cand_sha = sha(cand)
        self.lib_sha = sha(cand2)
        self.runner_sha = hashlib.sha256(b"runner\n").hexdigest()
        spec = {
            "schema": "kb_musa_release_spec/1.0.0", "release": "test", "paper_type": "undecided",
            "objects": {"primary_candidates": 1, "repair_candidates": 0, "library_baselines": 1},
            "scope": {"tasks": 1, "candidate_files": 2},
            "environment": {"device_instance_ids": [DEV], "snapshot_ids": [SNAP]},
            "protocol": {"version": "t"},
            "matrix": {},
        }
        write(os.path.join(self.root, "release", "release_spec.json"), spec)
        objects = [
            {"path": "level2/problem_001/model_new.py", "object_type": "primary_candidate",
             "level": 2, "problem_id": 1, "sha256": self.cand_sha},
            {"path": "solutions/l3_library/problem_001/model_new.py", "object_type": "library_baseline",
             "level": 3, "problem_id": 1, "sha256": self.lib_sha},
        ]
        write(os.path.join(self.root, "MANIFEST.json"),
              {"schema": "kb_musa_manifest/2.0.0", "objects": objects, "control": [],
               "counts": {"objects": 2, "primary_candidate": 1, "repair_candidate": 0,
                          "library_baseline": 1, "tasks": 1}})
        write(os.path.join(self.root, "release", "selected_candidates.json"),
              {"schema": "kb_musa_selected/1.0.0", "selected": [
                  {"level": 2, "problem_id": 1, "arm": "primary",
                   "path": "level2/problem_001/model_new.py", "sha256": self.cand_sha}],
               "library": [{"level": 3, "problem_id": 1, "arm": "library",
                            "path": "solutions/l3_library/problem_001/model_new.py", "sha256": self.lib_sha}]})
        ev = os.path.join(self.evidence, "l2_cand_001.json")
        ev2 = os.path.join(self.evidence, "l2_cand_001_s1.json")
        for path, seed in ((ev, 0), (ev2, 1)):
            write(path, {"schema": "kb_musa_candidate/1.0.0", "result": "candidate_correctness_pass",
                         "candidate_sha256": self.cand_sha, "seed": seed,
                         "input_transform": "none", "device_instance_id": DEV, "snapshot_id": SNAP,
                         "runner_sha256": self.runner_sha, "max_abs_diff": 1e-6, "run_id": f"r{seed}"})
        ev3 = os.path.join(self.evidence, "l3_cand_001.json")
        write(ev3, {"schema": "kb_musa_candidate/1.0.0", "result": "candidate_correctness_pass",
                    "candidate_sha256": self.lib_sha, "seed": 0, "input_transform": "none",
                    "device_instance_id": DEV, "snapshot_id": SNAP, "runner_sha256": self.runner_sha,
                    "max_abs_diff": 1e-6, "run_id": "rlib"})
        cells = [
            self.cell("L2-P001-primary-s0", 2, 1, "primary", 0, "cpu_fp32",
                      "candidate_correctness_pass", self.cand_sha, ev, "r0"),
            self.cell("L2-P001-primary-s1", 2, 1, "primary", 1, "cpu_fp32",
                      "candidate_correctness_pass", self.cand_sha, ev2, "r1"),
            self.cell("L3-P001-library-s0", 3, 1, "library", 0, "cpu_fp32",
                      "candidate_correctness_pass", self.lib_sha, ev3, "rlib"),
        ]
        write(os.path.join(self.root, "verification", "matrix.json"),
              {"schema": "kb_musa_matrix/1.0.0", "release": "test", "protocol_version": "t",
               "runner_sha256": self.runner_sha, "cells": cells})
        self.status = {"schema": "kb_musa_status/1.0.0", "release": "test", "protocol_version": "t",
                       "runner_sha256": self.runner_sha,
                       "counts": {"cells": 3, "tasks": 1, "library_baselines": 1, "candidate_files": 2,
                                  "candidate_correctness_pass": 3, "candidate_correctness_mismatch": 0,
                                  "blocked": 0, "unknown": 0, "legacy_unreproducible": 0, "missing": 0,
                                  "same_device_parity_pass": 0, "same_device_parity_mismatch": 0},
                       "by_cell": [{"cell_id": c["cell_id"], "level": c["level"], "problem_id": c["problem_id"],
                                    "arm": c["arm"], "seed": c["seed"],
                                    "input_transform": c["input_transform"], "reference": c["reference"],
                                    "status": c["status"], "runner_current": True} for c in cells]}
        write(os.path.join(self.root, "verification", "status.json"), self.status)
        write(os.path.join(self.root, "release", "provenance.json"),
              {"schema": "kb_musa_provenance/1.0.0", "objects": [
                  {"path": "level2/problem_001/model_new.py", "candidate_sha256": self.cand_sha,
                   "license": "MIT"},
                  {"path": "solutions/l3_library/problem_001/model_new.py", "candidate_sha256": self.lib_sha,
                   "license": "MIT"}]})

    def cell(self, cid, level, pid, arm, seed, ref, status, csha, ev, run_id):
        return {"cell_id": cid, "level": level, "problem_id": pid, "arm": arm, "seed": seed,
                "input_transform": "none", "reference": ref, "status": status,
                "candidate_path": "level2/problem_001/model_new.py" if arm == "primary"
                else "solutions/l3_library/problem_001/model_new.py",
                "candidate_sha256": csha, "runner_sha256": self.runner_sha, "runner_current": True,
                "device_instance_id": DEV, "snapshot_id": SNAP, "max_abs_diff": 1e-6,
                "dtype_match": True, "evidence_path": ev, "run_id": run_id}

    def validate(self):
        return vr.validate(self.root, [])

    def close(self):
        shutil.rmtree(self.root, ignore_errors=True)


class TestValidateRelease(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture()

    def tearDown(self):
        self.fx.close()

    def _mutate(self, rel, fn):
        path = os.path.join(self.fx.root, rel)
        data = vr.strict_load(path)
        fn(data)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=1)

    def test_valid(self):
        ok, errors, summary = self.fx.validate()
        self.assertTrue(ok, errors)
        self.assertEqual(summary["cells"], 3)

    def test_nan_rejected(self):
        path = os.path.join(self.fx.root, "verification", "status.json")
        text = open(path, encoding="utf-8").read().replace('"cells": 3', '"cells": NaN')
        open(path, "w", encoding="utf-8").write(text)
        ok, errors, _ = self.fx.validate()
        self.assertFalse(ok)
        self.assertTrue(any("valid JSON" in e or "non-finite" in e for e in errors))

    def test_missing_device(self):
        self._mutate("verification/matrix.json",
                     lambda d: d["cells"][0].pop("device_instance_id"))
        ok, errors, _ = self.fx.validate()
        self.assertFalse(ok)
        self.assertTrue(any("device" in e for e in errors))

    def test_selected_sha_mismatch(self):
        self._mutate("release/selected_candidates.json",
                     lambda d: d["selected"][0].update({"sha256": "b" * 64}))
        ok, errors, _ = self.fx.validate()
        self.assertFalse(ok)

    def test_duplicate_cell(self):
        self._mutate("verification/matrix.json",
                     lambda d: d["cells"].append(dict(d["cells"][0])))
        ok, errors, _ = self.fx.validate()
        self.assertFalse(ok)
        self.assertTrue(any("duplicate cell" in e for e in errors))

    def test_unknown_status(self):
        self._mutate("verification/matrix.json",
                     lambda d: d["cells"][0].update({"status": "definitely_not_a_status"}))
        ok, errors, _ = self.fx.validate()
        self.assertFalse(ok)

    def test_duplicate_run_id(self):
        def fn(d):
            d["cells"][1]["run_id"] = d["cells"][0]["run_id"]
        self._mutate("verification/matrix.json", fn)
        ok, errors, _ = self.fx.validate()
        self.assertFalse(ok)
        self.assertTrue(any("duplicate run_id" in e for e in errors))

    def test_missing_evidence(self):
        def fn(d):
            d["cells"][0]["evidence_path"] = os.path.join(self.fx.root, "nope.json")
        self._mutate("verification/matrix.json", fn)
        ok, errors, _ = self.fx.validate()
        self.assertFalse(ok)
        self.assertTrue(any("evidence missing" in e for e in errors))

    def test_provenance_missing(self):
        self._mutate("release/provenance.json", lambda d: d["objects"].pop())
        ok, errors, _ = self.fx.validate()
        self.assertFalse(ok)
        self.assertTrue(any("provenance" in e for e in errors))

    def test_dtype_gate(self):
        def fn(d):
            d["cells"][0]["dtype_match"] = False
        self._mutate("verification/matrix.json", fn)
        ok, errors, _ = self.fx.validate()
        self.assertFalse(ok)
        self.assertTrue(any("dtype_match" in e for e in errors))

    def test_status_count_mismatch(self):
        self._mutate("verification/status.json",
                     lambda d: d["counts"].update({"candidate_correctness_pass": 99}))
        ok, errors, _ = self.fx.validate()
        self.assertFalse(ok)
        self.assertTrue(any("status" in e for e in errors))


if __name__ == "__main__":
    unittest.main()
