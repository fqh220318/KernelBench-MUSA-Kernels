"""kb-musa-v4 control-plane tests: one valid fixture plus targeted counterexamples."""
from __future__ import annotations

import json
import os
import sys
import shutil
import tempfile
import unittest

import fixtures

FIXTURE = {}
TMP = None


def setUpModule():
    global TMP
    TMP = tempfile.mkdtemp(prefix="kbv4-tests-")
    try:
        fx = fixtures.make_fixture(TMP)
        built = fixtures.run_builder(fx)
        assert built.returncode == 0, built.stdout + built.stderr
        checked = fixtures.run_validator(fx)
        assert checked.returncode == 0, checked.stdout + checked.stderr
        FIXTURE.update(fx)
    except Exception:
        shutil.rmtree(TMP, ignore_errors=True)
        raise


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


def copy_fx(case=None):
    base = tempfile.mkdtemp(prefix="kbv4-copy-")
    if case is not None:
        case.addCleanup(shutil.rmtree, base, True)
    root = os.path.join(base, "repo")
    ev = os.path.join(base, "evidence")
    evr = os.path.join(base, "eval")
    shutil.copytree(FIXTURE["root"], root, dirs_exist_ok=True)
    shutil.copytree(FIXTURE["evidence"], ev, dirs_exist_ok=True)
    shutil.copytree(FIXTURE["eval_repo"], evr, dirs_exist_ok=True)
    return {"root": root, "evidence": ev, "eval_repo": evr, "identity": FIXTURE["identity"],
            "spec": FIXTURE["spec"], "contract": FIXTURE["contract"],
            "selected": FIXTURE["selected"], "cells": FIXTURE["cells"]}


def refresh_index(ev):
    files = []
    for base, _dirs, names in os.walk(ev):
        for name in names:
            path = os.path.join(base, name)
            rel = os.path.relpath(path, ev).replace(os.sep, "/")
            if rel == "EVIDENCE_INDEX.json":
                continue
            files.append({"path": rel, "bytes": os.path.getsize(path),
                          "sha256": fixtures.sha256_file(path)})
    files.sort(key=lambda f: f["path"])
    fixtures.dump(os.path.join(ev, "EVIDENCE_INDEX.json"),
                  {"schema": "kb_musa_evidence_index/4.0.0", "protocol_version": "kb-musa-v4",
                   "files": files})


def selected_record(fx, index=0):
    sel = fixtures.load(os.path.join(fx["evidence"], "EVIDENCE_SELECTION.json"))
    entry = sel["cells"][index]
    path = os.path.join(fx["evidence"], entry["record_path"])
    return sel, entry, path, fixtures.load(path)


def rewrite_record(fx, mutate, index=0):
    sel, entry, path, rec = selected_record(fx, index)
    mutate(rec)
    fixtures.dump(path, rec)
    entry["record_sha256"] = fixtures.sha256_file(path)
    fixtures.dump(os.path.join(fx["evidence"], "EVIDENCE_SELECTION.json"), sel)
    refresh_index(fx["evidence"])


def errors_of(proc):
    try:
        return json.loads(proc.stdout).get("errors", [])
    except Exception:  # noqa: BLE001
        return [proc.stdout, proc.stderr]


class TestReleaseFixture(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(fixtures.run_validator(FIXTURE).returncode, 0)

    def test_portable_move(self):
        fx = copy_fx(self)
        moved = tempfile.mkdtemp(prefix="kbv4-moved-")
        self.addCleanup(shutil.rmtree, moved, True)
        shutil.copytree(fx["root"], os.path.join(moved, "r"), dirs_exist_ok=True)
        shutil.copytree(fx["evidence"], os.path.join(moved, "e"), dirs_exist_ok=True)
        shutil.copytree(fx["eval_repo"], os.path.join(moved, "v"), dirs_exist_ok=True)
        fx2 = {"root": os.path.join(moved, "r"), "evidence": os.path.join(moved, "e"),
               "eval_repo": os.path.join(moved, "v")}
        self.assertEqual(fixtures.run_validator(fx2).returncode, 0)

    def test_unindexed_extra_file(self):
        fx = copy_fx(self)
        with open(os.path.join(fx["evidence"], "extra.json"), "w", encoding="utf-8") as fh:
            fh.write("{}")
        proc = fixtures.run_validator(fx)
        self.assertNotEqual(proc.returncode, 0)
        self.assertTrue(any("index coverage" in e or "extra" in e for e in errors_of(proc)))

    def test_one_e_9999(self):
        fx = copy_fx(self)
        path = os.path.join(fx["evidence"], "runs", "huge.json")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write('{"v": 1e9999}')
        refresh_index(fx["evidence"])
        proc = fixtures.run_validator(fx)
        self.assertNotEqual(proc.returncode, 0)
        self.assertTrue(any("non-finite" in e for e in errors_of(proc)), errors_of(proc)[:3])

    def test_one_e_9999_negative(self):
        fx = copy_fx(self)
        path = os.path.join(fx["evidence"], "runs", "huge2.json")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write('{"v": -1e9999}')
        refresh_index(fx["evidence"])
        proc = fixtures.run_validator(fx)
        self.assertNotEqual(proc.returncode, 0)
        self.assertTrue(any("non-finite" in e for e in errors_of(proc)))

    def test_unselected_corrupt_record(self):
        fx = copy_fx(self)
        rel = "runs/" + "f" * 32 + "/record.json"
        os.makedirs(os.path.dirname(os.path.join(fx["evidence"], rel)), exist_ok=True)
        with open(os.path.join(fx["evidence"], rel), "w", encoding="utf-8") as fh:
            fh.write("{broken")
        refresh_index(fx["evidence"])
        proc = fixtures.run_validator(fx)
        self.assertNotEqual(proc.returncode, 0)
        self.assertTrue(any("strict JSON" in e or "JSON" in e for e in errors_of(proc)))

    def test_unselected_wrong_protocol_record(self):
        fx = copy_fx(self)
        rel = "runs/" + "e" * 32 + "/record.json"
        os.makedirs(os.path.dirname(os.path.join(fx["evidence"], rel)), exist_ok=True)
        fixtures.dump(os.path.join(fx["evidence"], rel),
                      {"schema": "kb_musa_run/4.0.0", "protocol_version": "kb-musa-v2"})
        refresh_index(fx["evidence"])
        proc = fixtures.run_validator(fx)
        self.assertNotEqual(proc.returncode, 0)

    def test_path_traversal_rejected(self):
        fx = copy_fx(self)
        sel = fixtures.load(os.path.join(fx["evidence"], "EVIDENCE_SELECTION.json"))
        sel["cells"][0]["record_path"] = "../../etc/passwd"
        fixtures.dump(os.path.join(fx["evidence"], "EVIDENCE_SELECTION.json"), sel)
        refresh_index(fx["evidence"])
        proc = fixtures.run_validator(fx)
        self.assertNotEqual(proc.returncode, 0)
        self.assertTrue(any("unsafe" in e or "record" in e for e in errors_of(proc)))

    def test_absolute_path_rejected(self):
        fx = copy_fx(self)
        sel = fixtures.load(os.path.join(fx["evidence"], "EVIDENCE_SELECTION.json"))
        sel["cells"][0]["record_path"] = "/root/secret/record.json"
        fixtures.dump(os.path.join(fx["evidence"], "EVIDENCE_SELECTION.json"), sel)
        proc = fixtures.run_validator(fx)
        self.assertNotEqual(proc.returncode, 0)

    def test_missing_required_artifact(self):
        fx = copy_fx(self)
        os.remove(os.path.join(fx["root"], "verification", "numeric_report.json"))
        proc = fixtures.run_validator(fx)
        self.assertNotEqual(proc.returncode, 0)
        self.assertTrue(any("required artifact" in e for e in errors_of(proc)))

    def test_forged_pass_allclose_false(self):
        fx = copy_fx(self)
        rewrite_record(fx, lambda r: r.update({"allclose": False}))
        proc = fixtures.run_validator(fx)
        self.assertNotEqual(proc.returncode, 0)
        self.assertTrue(any("pass without raw gates" in e for e in errors_of(proc)), errors_of(proc)[:3])

    def test_forged_pass_dtype_false(self):
        fx = copy_fx(self)
        rewrite_record(fx, lambda r: r.update({"dtype_match": False}))
        proc = fixtures.run_validator(fx)
        self.assertNotEqual(proc.returncode, 0)
        self.assertTrue(any("pass without raw gates" in e for e in errors_of(proc)))

    def test_forged_tolerance(self):
        fx = copy_fx(self)
        rewrite_record(fx, lambda r: r["tolerance"].update({"atol": 999.0}))
        proc = fixtures.run_validator(fx)
        self.assertNotEqual(proc.returncode, 0)
        self.assertTrue(any("tolerance" in e for e in errors_of(proc)))

    def test_forged_dependency(self):
        fx = copy_fx(self)
        rewrite_record(fx, lambda r: r["dependency_hashes"].update({"runner": "0" * 64}))
        proc = fixtures.run_validator(fx)
        self.assertNotEqual(proc.returncode, 0)
        self.assertTrue(any("dependency" in e for e in errors_of(proc)), errors_of(proc)[:3])

    def test_forged_device(self):
        fx = copy_fx(self)
        rewrite_record(fx, lambda r: r.update({"device_instance_id": "gpu-deadbeefdeadbeef"}))
        proc = fixtures.run_validator(fx)
        self.assertNotEqual(proc.returncode, 0)
        self.assertTrue(any("device" in e for e in errors_of(proc)))

    def test_forged_evidence_commit(self):
        fx = copy_fx(self)
        rewrite_record(fx, lambda r: r.update({"evidence_code_commit": "b" * 40}))
        proc = fixtures.run_validator(fx)
        self.assertNotEqual(proc.returncode, 0)
        self.assertTrue(any("evidence commit" in e for e in errors_of(proc)))

    def test_seed_mismatch(self):
        fx = copy_fx(self)
        rewrite_record(fx, lambda r: r.update({"seed": 999}))
        proc = fixtures.run_validator(fx)
        self.assertNotEqual(proc.returncode, 0)
        self.assertTrue(any("seed" in e for e in errors_of(proc)))

    def test_empty_coverage(self):
        fx = copy_fx(self)
        path = os.path.join(fx["root"], "verification", "kernel_coverage.json")
        cov = fixtures.load(path)
        cov["candidates"] = []
        cov["counts"] = {"total": 0, "kernel": 0, "port": 0, "failed": 0}
        fixtures.dump(path, cov)
        proc = fixtures.run_validator(fx)
        self.assertNotEqual(proc.returncode, 0)
        self.assertTrue(any("coverage" in e for e in errors_of(proc)))

    def test_forged_coverage_counts(self):
        fx = copy_fx(self)
        path = os.path.join(fx["root"], "verification", "kernel_coverage.json")
        cov = fixtures.load(path)
        cov["counts"]["kernel"] += 1
        fixtures.dump(path, cov)
        proc = fixtures.run_validator(fx)
        self.assertNotEqual(proc.returncode, 0)
        self.assertTrue(any("coverage count" in e for e in errors_of(proc)))

    def test_numeric_wrong_run_set(self):
        fx = copy_fx(self)
        path = os.path.join(fx["root"], "verification", "numeric_report.json")
        num = fixtures.load(path)
        num["source_run_ids"] = num["source_run_ids"][:-1]
        fixtures.dump(path, num)
        proc = fixtures.run_validator(fx)
        self.assertNotEqual(proc.returncode, 0)
        self.assertTrue(any("numeric" in e for e in errors_of(proc)))

    def test_audit_syntax_bad(self):
        fx = copy_fx(self)
        path = os.path.join(fx["root"], "verification", "static_audit.json")
        audit = fixtures.load(path)
        audit["syntax_bad"] = 1
        fixtures.dump(path, audit)
        proc = fixtures.run_validator(fx)
        self.assertNotEqual(proc.returncode, 0)

    def test_builder_check_valid(self):
        fx = copy_fx(self)
        proc = fixtures.run_builder(fx)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        check = __import__("subprocess").run(
            [__import__("sys").executable, os.path.join(fx["root"], "tools", "build_manifest.py"),
             "--root", fx["root"], "--evidence-root", fx["evidence"],
             "--selection", os.path.join(fx["evidence"], "EVIDENCE_SELECTION.json"),
             "--identity", os.path.join(fx["root"], "release", "release_identity.json"),
             "--eval-repo", fx["eval_repo"], "--check"],
            capture_output=True, text=True)
        self.assertEqual(check.returncode, 0, check.stdout + check.stderr)

    def test_builder_check_partial_is_nonzero(self):
        fx = copy_fx(self)
        sel = fixtures.load(os.path.join(fx["evidence"], "EVIDENCE_SELECTION.json"))
        sel["cells"] = sel["cells"][1:]
        fixtures.dump(os.path.join(fx["evidence"], "EVIDENCE_SELECTION.json"), sel)
        check = __import__("subprocess").run(
            [__import__("sys").executable, os.path.join(fx["root"], "tools", "build_manifest.py"),
             "--root", fx["root"], "--evidence-root", fx["evidence"],
             "--selection", os.path.join(fx["evidence"], "EVIDENCE_SELECTION.json"),
             "--identity", os.path.join(fx["root"], "release", "release_identity.json"),
             "--eval-repo", fx["eval_repo"], "--check"],
            capture_output=True, text=True)
        self.assertNotEqual(check.returncode, 0, check.stdout)

    def test_builder_check_diff_is_nonzero(self):
        fx = copy_fx(self)
        path = os.path.join(fx["root"], "verification", "matrix.json")
        matrix = fixtures.load(path)
        matrix["cells"][0]["status"] = "blocked"
        fixtures.dump(path, matrix)
        check = __import__("subprocess").run(
            [__import__("sys").executable, os.path.join(fx["root"], "tools", "build_manifest.py"),
             "--root", fx["root"], "--evidence-root", fx["evidence"],
             "--selection", os.path.join(fx["evidence"], "EVIDENCE_SELECTION.json"),
             "--identity", os.path.join(fx["root"], "release", "release_identity.json"),
             "--eval-repo", fx["eval_repo"], "--check"],
            capture_output=True, text=True)
        self.assertNotEqual(check.returncode, 0)

    def test_independent_expansion_matches(self):
        import sys
        sys.path.insert(0, os.path.join(FIXTURE["root"], "tools"))
        import cellid
        import validate_release
        spec = json.loads(json.dumps(FIXTURE["spec"]))
        spec["matrix"]["selection_sets"][0]["seeds"] = [0, 1, 2]
        spec["matrix"]["expected_cells"] = 854
        sel = FIXTURE["selected"]
        a = cellid.expand_cells(spec, sel)
        b = validate_release.independent_expand(spec, sel)
        self.assertEqual(len(a), 854)
        self.assertEqual([c["cell_id"] for c in a], [c["cell_id"] for c in b])
        self.assertEqual([(c["seed"], c["arm"], c["reference"]) for c in a],
                         [(c["seed"], c["arm"], c["reference"]) for c in b])


class TestRunnerCpu(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="kbv4-runner-")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.eval = os.path.join(self.tmp, "eval")
        os.makedirs(os.path.join(self.eval, "src", "kernelbench"), exist_ok=True)
        os.makedirs(os.path.join(self.eval, "KernelBench", "level2"), exist_ok=True)
        with open(os.path.join(self.eval, "src", "kernelbench", "correctness.py"), "w") as fh:
            fh.write("# fixture\n")
        with open(os.path.join(self.eval, "src", "kernelbench", "musa_extension.py"), "w") as fh:
            fh.write("# fixture\n")
        self.cand = os.path.join(self.tmp, "cands", "problem_001")
        os.makedirs(self.cand)
        self.ev = os.path.join(self.tmp, "ev")

    def _write(self, ref_forward, cand_forward):
        with open(os.path.join(self.eval, "KernelBench", "level2", "1_Test.py"), "w") as fh:
            fh.write(f"""
import torch
class Model(torch.nn.Module):
    def forward(self, x):
        {ref_forward}
def get_init_inputs():
    return []
def get_inputs():
    return [torch.ones(4)]
""")
        with open(os.path.join(self.cand, "model_new.py"), "w") as fh:
            fh.write(f"""
import torch
class ModelNew(torch.nn.Module):
    def forward(self, x):
        {cand_forward}
""")

    def _run(self, extra):
        import subprocess
        import sys
        cmd = [sys.executable, os.path.join(FIXTURE["root"], "tools", "verify_candidate.py"),
               "--root", FIXTURE["root"], "--eval-repo", self.eval, "--evidence-root", self.ev,
               "--level", "2", "--ids", "1", "--candidate-root", os.path.join(self.tmp, "cands"),
               "--seed", "0", "--device", "cpu", "--reference", "cpu_fp32",
               "--identity", os.path.join(self.tmp, "no_identity.json")] + extra
        return subprocess.run(cmd, capture_output=True, text=True, timeout=180)

    def _record(self):
        import glob
        path = glob.glob(os.path.join(self.ev, "runs", "*", "record.json"))[0]
        return json.load(open(path))

    def test_raw_dtype_gate(self):
        self._write("return x.double()", "return x.float()")
        self._run(["--diagnostic", "--allow-eval-mismatch", "--allow-dirty"])
        rec = self._record()
        self.assertEqual(rec["result"], "candidate_correctness_mismatch")
        self.assertFalse(rec["dtype_match"])
        self.assertEqual(rec["reference_raw_dtypes"], ["torch.float64"])
        self.assertEqual(rec["raw_dtypes"], ["torch.float32"])
        self.assertFalse(rec["formal"])

    def test_structure_gate(self):
        self._write("return (x, x + 1)", "return x")
        self._run(["--diagnostic", "--allow-eval-mismatch", "--allow-dirty"])
        rec = self._record()
        self.assertEqual(rec["result"], "candidate_correctness_mismatch")
        self.assertFalse(rec["structure_match"])

    def test_output_count_gate(self):
        self._write("return (x, x + 1)", "return (x,)")
        self._run(["--diagnostic", "--allow-eval-mismatch", "--allow-dirty"])
        rec = self._record()
        self.assertEqual(rec["result"], "candidate_correctness_mismatch")
        self.assertFalse(rec["count_match"])

    def test_numeric_mismatch(self):
        self._write("return x", "return x + 5")
        self._run(["--diagnostic", "--allow-eval-mismatch", "--allow-dirty"])
        self.assertEqual(self._record()["result"], "candidate_correctness_mismatch")

    def test_formal_tolerance_override_rejected(self):
        self._write("return x", "return x")
        proc = self._run(["--atol", "99"])
        self.assertEqual(proc.returncode, 2)
        self.assertIn("frozen contract", proc.stderr)

    def test_formal_eval_bypass_rejected(self):
        self._write("return x", "return x")
        proc = self._run(["--allow-eval-mismatch"])
        self.assertEqual(proc.returncode, 2)

    def test_diagnostic_tolerance_override(self):
        self._write("return x", "return x + 5")
        self._run(["--diagnostic", "--allow-eval-mismatch", "--allow-dirty",
                   "--atol", "100", "--rtol", "100"])
        rec = self._record()
        self.assertEqual(rec["result"], "candidate_correctness_pass")
        self.assertFalse(rec["formal"])

    def test_candidate_exception_blocked(self):
        self._write("return x", "raise RuntimeError('boom')")
        self._run(["--diagnostic", "--allow-eval-mismatch", "--allow-dirty"])
        rec = self._record()
        self.assertEqual(rec["result"], "blocked")
        self.assertEqual(rec["error_type"], "RuntimeError")




class TestExactIntegerRunner(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="kbv4-int-")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.eval = os.path.join(self.tmp, "eval")
        os.makedirs(os.path.join(self.eval, "src", "kernelbench"), exist_ok=True)
        os.makedirs(os.path.join(self.eval, "KernelBench", "level2"), exist_ok=True)
        with open(os.path.join(self.eval, "src", "kernelbench", "correctness.py"), "w") as fh:
            fh.write("# fixture\n")
        with open(os.path.join(self.eval, "src", "kernelbench", "musa_extension.py"), "w") as fh:
            fh.write("# fixture\n")
        self.cand = os.path.join(self.tmp, "cands", "problem_001")
        os.makedirs(self.cand)
        self.ev = os.path.join(self.tmp, "ev")

    def _write(self, ref_code, cand_code):
        with open(os.path.join(self.eval, "KernelBench", "level2", "1_Test.py"), "w") as fh:
            fh.write("import torch\nclass Model(torch.nn.Module):\n    def forward(self, x):\n"
                     f"        {ref_code}\n"
                     "def get_init_inputs():\n    return []\n"
                     "def get_inputs():\n    return [torch.ones(1)]\n")
        with open(os.path.join(self.cand, "model_new.py"), "w") as fh:
            fh.write("import torch\nclass ModelNew(torch.nn.Module):\n    def forward(self, x):\n"
                     f"        {cand_code}\n")

    def _run(self):
        import subprocess
        cmd = [sys.executable, os.path.join(FIXTURE["root"], "tools", "verify_candidate.py"),
               "--root", FIXTURE["root"], "--eval-repo", self.eval, "--evidence-root", self.ev,
               "--level", "2", "--ids", "1", "--candidate-root", os.path.join(self.tmp, "cands"),
               "--seed", "0", "--device", "cpu", "--reference", "cpu_fp32",
               "--identity", os.path.join(self.tmp, "no.json"),
               "--diagnostic", "--allow-eval-mismatch", "--allow-dirty"]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=180)

    def _rec(self):
        import glob
        path = glob.glob(os.path.join(self.ev, "runs", "*", "record.json"))[0]
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    def test_int64_precision_counterexample(self):
        self._write("return torch.tensor([16777216], dtype=torch.int64)",
                    "return torch.tensor([16777217], dtype=torch.int64)")
        self._run()
        rec = self._rec()
        self.assertEqual(rec["result"], "candidate_correctness_mismatch")
        self.assertEqual(rec["comparison_mode"], "exact")
        self.assertEqual(rec["mismatch_count"], 1)

    def test_int64_rtol_counterexample(self):
        self._write("return torch.tensor([4094], dtype=torch.int64)",
                    "return torch.tensor([4095], dtype=torch.int64)")
        self._run()
        rec = self._rec()
        self.assertEqual(rec["result"], "candidate_correctness_mismatch")
        self.assertEqual(rec["comparison_mode"], "exact")
        self.assertEqual(rec["first_diff"]["reference_value"], 4094)

    def test_int64_equal_passes_exact(self):
        self._write("return torch.tensor([4094], dtype=torch.int64)",
                    "return torch.tensor([4094], dtype=torch.int64)")
        self._run()
        rec = self._rec()
        self.assertEqual(rec["result"], "candidate_correctness_pass")
        self.assertEqual(rec["comparison_mode"], "exact")
        self.assertEqual(rec["mismatch_count"], 0)

    def test_int32_vs_int64_fails_dtype(self):
        self._write("return torch.tensor([4], dtype=torch.int32)",
                    "return torch.tensor([4], dtype=torch.int64)")
        self._run()
        rec = self._rec()
        self.assertEqual(rec["result"], "candidate_correctness_mismatch")
        self.assertFalse(rec["dtype_match"])


class TestV4SemanticRegressions(unittest.TestCase):
    def _mutate_parity(self, fx):
        sel = fixtures.load(os.path.join(fx["evidence"], "EVIDENCE_SELECTION.json"))
        entry = next(e for e in sel["cells"] if "parity" in e["cell_id"])
        path = os.path.join(fx["evidence"], entry["record_path"])
        rec = fixtures.load(path)
        rec["result"] = "candidate_correctness_pass"
        fixtures.dump(path, rec)
        entry["record_sha256"] = fixtures.sha256_file(path)
        fixtures.dump(os.path.join(fx["evidence"], "EVIDENCE_SELECTION.json"), sel)
        refresh_index(fx["evidence"])

    def test_parity_to_candidate_rejected(self):
        fx = copy_fx(self)
        self._mutate_parity(fx)
        b = fixtures.run_builder(fx)
        self.assertNotEqual(b.returncode, 0, b.stdout)
        v = fixtures.run_validator(fx)
        self.assertNotEqual(v.returncode, 0, v.stdout)

    def test_cleared_output_metadata_rejected(self):
        fx = copy_fx(self)

        def mutate(rec):
            rec["outputs"] = []
            rec["reference_outputs"] = []
            rec["raw_dtypes"] = []
            rec["reference_raw_dtypes"] = []
            rec["relative_error"] = None
            rec["worst_error"] = None
        rewrite_record(fx, mutate)
        b = fixtures.run_builder(fx)
        self.assertNotEqual(b.returncode, 0, b.stdout)

    def test_matrix_object_type_non_null(self):
        fx = copy_fx(self)
        b = fixtures.run_builder(fx)
        self.assertEqual(b.returncode, 0, b.stdout)
        matrix = fixtures.load(os.path.join(fx["root"], "verification", "matrix.json"))
        self.assertTrue(all(c.get("object_type") for c in matrix["cells"]))


if __name__ == "__main__":
    unittest.main()
