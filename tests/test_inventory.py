"""Source inventory checks run without torch, torch_musa, or task execution."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from kernelbench.dataset import TaskInventoryError, get_task, list_tasks

ROOT = Path(__file__).resolve().parents[1]


class InventoryTests(unittest.TestCase):
    def test_pinned_tasks_are_complete_and_unchanged(self):
        tasks = list_tasks(ROOT)
        self.assertEqual(Counter(t.level for t in tasks), {1: 100, 2: 100, 3: 50})
        for level, count in ((1, 100), (2, 100), (3, 50)):
            self.assertEqual({t.problem_id for t in tasks if t.level == level}, set(range(1, count + 1)))
        self.assertEqual({t.reference_status for t in tasks}, {"not_audited"})

    def test_lookup_reads_real_source_without_loading_torch(self):
        self.assertIn("class Model", get_task(ROOT, 1, 25).read_source())
        with self.assertRaisesRegex(TaskInventoryError, "Unknown task"):
            get_task(ROOT, 1, 101)

    def fixture(self, directory):
        root = Path(directory)
        source = root / "KernelBench/level1/1_example.py"
        source.parent.mkdir(parents=True)
        data = b"raise RuntimeError('Inventory must never execute this task')\n"
        source.write_bytes(data)
        entry = {"level": 1, "problem_id": 1, "path": str(source.relative_to(root)),
                 "source_sha256": hashlib.sha256(data).hexdigest(), "reference_status": "not_audited"}
        (root / "docs").mkdir()
        self.write_manifest(root, [entry])
        return root, source, entry

    @staticmethod
    def write_manifest(root, entries):
        (root / "docs/task_manifest.json").write_text(json.dumps({"tasks": entries}), encoding="utf-8")

    def test_relocated_source_and_integrity_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root, source, _ = self.fixture(directory)
            self.assertEqual(list_tasks(root)[0].path, source)
            source.write_text("changed")
            with self.assertRaisesRegex(TaskInventoryError, "Source hash mismatch"):
                list_tasks(root)

    def test_missing_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root, source, _ = self.fixture(directory)
            source.unlink()
            with self.assertRaisesRegex(TaskInventoryError, "Missing source"):
                list_tasks(root)

    def test_duplicate_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root, _, entry = self.fixture(directory)
            self.write_manifest(root, [entry, entry])
            with self.assertRaisesRegex(TaskInventoryError, "Duplicate task"):
                list_tasks(root)

    def test_path_traversal_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root, _, entry = self.fixture(directory)
            entry["path"] = "../outside.py"
            self.write_manifest(root, [entry])
            with self.assertRaisesRegex(TaskInventoryError, "escapes checkout"):
                list_tasks(root)

    def test_import_has_no_accelerator_side_effects(self):
        code = "import sys; import kernelbench.dataset; assert 'torch' not in sys.modules; assert 'torch_musa' not in sys.modules"
        subprocess.run([sys.executable, "-B", "-c", code], check=True)


if __name__ == "__main__":
    unittest.main()
