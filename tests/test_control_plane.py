import json
import os
import shutil
import tempfile
import unittest

from fixtures import (dump, load, make_evidence, make_root, run_builder,
                      run_validator, sha256_file)


def copy_fixture(tmp):
    root = os.path.join(tmp, "repo")
    ev = os.path.join(tmp, "evidence")
    shutil.copytree(os.path.join(CASE.root, ""), root, dirs_exist_ok=True)
    shutil.copytree(CASE.ev, ev, dirs_exist_ok=True)
    return root, ev


class CASE:
    root = None
    ev = None
    tmp = None


def setUpModule():
    CASE.tmp = tempfile.mkdtemp(prefix="kbv2-fixture-")
    CASE.root, CASE.identity = make_root(CASE.tmp)
    CASE.ev = os.path.join(CASE.tmp, "evidence")
    make_evidence(CASE.ev, CASE.root, CASE.identity)
    built = run_builder(CASE.root, CASE.ev)
    assert built.returncode == 0, built.stdout + built.stderr
    checked = run_validator(CASE.root, CASE.ev)
    assert checked.returncode == 0, checked.stdout + checked.stderr


def tearDownModule():
    shutil.rmtree(CASE.tmp, ignore_errors=True)


def validator_errors(root, ev):
    r = run_validator(root, ev)
    try:
        payload = json.loads(r.stdout)
        return r.returncode, payload.get("errors", [])
    except Exception:  # noqa: BLE001
        return r.returncode, [r.stdout, r.stderr]


class TestControlPlane(unittest.TestCase):
    def mutate(self, root, ev, fn, rebuild=False):
        fn(root, ev)
        if rebuild:
            b = run_builder(root, ev)
            assert b.returncode != 0, "builder unexpectedly accepted mutated evidence"
        code, errors = validator_errors(root, ev)
        self.assertNotEqual(code, 0, f"validator accepted invalid evidence: {errors[:3]}")
        return errors

    def test_valid(self):
        code, errors = validator_errors(CASE.root, CASE.ev)
        self.assertEqual(code, 0, errors)

    def test_missing_required_seed(self):
        tmp = tempfile.mkdtemp()
        root, ev = copy_fixture(tmp)
        sel = load(os.path.join(ev, "EVIDENCE_SELECTION.json"))
        victim = next(c for c in sel["cells"] if c["cell_id"].endswith("-s1-none-cpu_fp32"))
        sel["cells"].remove(victim)
        dump(os.path.join(ev, "EVIDENCE_SELECTION.json"), sel)
        b = run_builder(root, ev)
        self.assertNotEqual(b.returncode, 0)
        code, errors = validator_errors(root, ev)
        self.assertNotEqual(code, 0)

    def test_duplicate_run_id(self):
        tmp = tempfile.mkdtemp()
        root, ev = copy_fixture(tmp)
        sel = load(os.path.join(ev, "EVIDENCE_SELECTION.json"))
        sel["cells"][1]["run_id"] = sel["cells"][0]["run_id"]
        dump(os.path.join(ev, "EVIDENCE_SELECTION.json"), sel)
        code, errors = validator_errors(root, ev)
        self.assertNotEqual(code, 0)
        self.assertTrue(any("duplicate run_id" in e for e in errors), errors[:3])

    def test_ambiguous_selection(self):
        tmp = tempfile.mkdtemp()
        root, ev = copy_fixture(tmp)
        sel = load(os.path.join(ev, "EVIDENCE_SELECTION.json"))
        sel["cells"].append(dict(sel["cells"][0]))
        dump(os.path.join(ev, "EVIDENCE_SELECTION.json"), sel)
        code, errors = validator_errors(root, ev)
        self.assertNotEqual(code, 0)
        self.assertTrue(any("duplicate selection" in e or "duplicate run_id" in e for e in errors), errors[:3])

    def _mutate_record(self, root, ev, mutate):
        sel = load(os.path.join(ev, "EVIDENCE_SELECTION.json"))
        entry = sel["cells"][0]
        path = os.path.join(ev, entry["record_path"])
        rec = load(path)
        mutate(rec)
        dump(path, rec)
        entry["record_sha256"] = sha256_file(path)
        dump(os.path.join(ev, "EVIDENCE_SELECTION.json"), sel)

    def test_runner_mismatch(self):
        tmp = tempfile.mkdtemp()
        root, ev = copy_fixture(tmp)
        self._mutate_record(root, ev, lambda r: r.update({"runner_sha256": "0" * 64}))
        code, errors = validator_errors(root, ev)
        self.assertNotEqual(code, 0)
        self.assertTrue(any("runner" in e for e in errors), errors[:3])

    def test_candidate_sha_mismatch(self):
        tmp = tempfile.mkdtemp()
        root, ev = copy_fixture(tmp)
        self._mutate_record(root, ev, lambda r: r.update({"candidate_sha256": "1" * 64}))
        code, errors = validator_errors(root, ev)
        self.assertNotEqual(code, 0)

    def test_device_mismatch(self):
        tmp = tempfile.mkdtemp()
        root, ev = copy_fixture(tmp)
        self._mutate_record(root, ev, lambda r: r.update({"device_instance_id": "gpu-deadbeefdeadbeef"}))
        code, errors = validator_errors(root, ev)
        self.assertNotEqual(code, 0)
        self.assertTrue(any("device" in e for e in errors), errors[:3])

    def test_snapshot_mismatch(self):
        tmp = tempfile.mkdtemp()
        root, ev = copy_fixture(tmp)
        self._mutate_record(root, ev, lambda r: r.update({"snapshot_id": "msnap-deadbeefdeadbeef"}))
        code, errors = validator_errors(root, ev)
        self.assertNotEqual(code, 0)

    def test_dtype_false_pass(self):
        tmp = tempfile.mkdtemp()
        root, ev = copy_fixture(tmp)
        self._mutate_record(root, ev, lambda r: r.update({"dtype_match": False}))
        code, errors = validator_errors(root, ev)
        self.assertNotEqual(code, 0)
        self.assertTrue(any("dtype" in e for e in errors), errors[:3])

    def test_unknown_result(self):
        tmp = tempfile.mkdtemp()
        root, ev = copy_fixture(tmp)
        self._mutate_record(root, ev, lambda r: r.update({"result": "definitely_not_a_result"}))
        code, errors = validator_errors(root, ev)
        self.assertNotEqual(code, 0)

    def test_non_finite_record(self):
        tmp = tempfile.mkdtemp()
        root, ev = copy_fixture(tmp)
        sel = load(os.path.join(ev, "EVIDENCE_SELECTION.json"))
        path = os.path.join(ev, sel["cells"][0]["record_path"])
        text = open(path, encoding="utf-8").read().replace('"max_abs_diff": 1e-06', '"max_abs_diff": NaN')
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        code, errors = validator_errors(root, ev)
        self.assertNotEqual(code, 0)

    def test_extra_formal_file(self):
        tmp = tempfile.mkdtemp()
        root, ev = copy_fixture(tmp)
        with open(os.path.join(ev, "runs", "zz_extra.json"), "w", encoding="utf-8") as fh:
            fh.write("{}\n")
        code, errors = validator_errors(root, ev)
        self.assertNotEqual(code, 0)
        self.assertTrue(any("index coverage" in e for e in errors), errors[:3])

    def test_corrupt_record(self):
        tmp = tempfile.mkdtemp()
        root, ev = copy_fixture(tmp)
        sel = load(os.path.join(ev, "EVIDENCE_SELECTION.json"))
        path = os.path.join(ev, sel["cells"][0]["record_path"])
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write('{"broken": ')
        code, errors = validator_errors(root, ev)
        self.assertNotEqual(code, 0)

    def test_status_row_tamper(self):
        tmp = tempfile.mkdtemp()
        root, ev = copy_fixture(tmp)
        path = os.path.join(root, "verification", "status.json")
        status = load(path)
        status["by_cell"][0]["status"] = "candidate_correctness_mismatch"
        dump(path, status)
        code, errors = validator_errors(root, ev)
        self.assertNotEqual(code, 0)
        self.assertTrue(any("by_cell" in e for e in errors), errors[:3])

    def test_status_count_tamper(self):
        tmp = tempfile.mkdtemp()
        root, ev = copy_fixture(tmp)
        path = os.path.join(root, "verification", "status.json")
        status = load(path)
        status["counts"]["candidate_correctness_pass"] += 1
        dump(path, status)
        code, errors = validator_errors(root, ev)
        self.assertNotEqual(code, 0)

    def test_machine_path_in_release(self):
        tmp = tempfile.mkdtemp()
        root, ev = copy_fixture(tmp)
        path = os.path.join(root, "verification", "matrix.json")
        matrix = load(path)
        matrix["cells"][0]["note_path"] = "/root/private/evidence.json"
        dump(path, matrix)
        code, errors = validator_errors(root, ev)
        self.assertNotEqual(code, 0)
        self.assertTrue(any("machine path" in e for e in errors), errors[:3])

    def test_missing_manifest(self):
        tmp = tempfile.mkdtemp()
        root, ev = copy_fixture(tmp)
        os.remove(os.path.join(root, "MANIFEST.json"))
        code, errors = validator_errors(root, ev)
        self.assertNotEqual(code, 0)

    def test_index_missing_entry(self):
        tmp = tempfile.mkdtemp()
        root, ev = copy_fixture(tmp)
        path = os.path.join(ev, "EVIDENCE_INDEX.json")
        index = load(path)
        index["files"].pop()
        dump(path, index)
        code, errors = validator_errors(root, ev)
        self.assertNotEqual(code, 0)

    def test_protocol_mismatch(self):
        tmp = tempfile.mkdtemp()
        root, ev = copy_fixture(tmp)
        self._mutate_record(root, ev, lambda r: r.update({"protocol_version": "kb-musa-v1"}))
        code, errors = validator_errors(root, ev)
        self.assertNotEqual(code, 0)

    def test_coverage_failed_row(self):
        tmp = tempfile.mkdtemp()
        root, ev = copy_fixture(tmp)
        cov = {"schema": "kb_musa_kernel_coverage/2.0.0", "protocol_version": "kb-musa-v2",
               "tool_sha256": "0" * 64, "kb_commit": "a" * 40,
               "eval_source_commit": "b" * 40, "device_instance_id": "gpu-x",
               "snapshot_id": "msnap-x",
               "candidates": [{"path": "level2/problem_001/model_new.py", "level": 2, "arm": "primary",
                               "sha256": sha256_file(os.path.join(root, "level2/problem_001/model_new.py")),
                               "run_id": "r", "ok": False, "runtime_arm": "failed", "total": 0}]}
        dump(os.path.join(root, "verification", "kernel_coverage.json"), cov)
        code, errors = validator_errors(root, ev)
        self.assertNotEqual(code, 0)
        self.assertTrue(any("coverage" in e for e in errors), errors[:3])


if __name__ == "__main__":
    unittest.main()
