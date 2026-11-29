"""R5-02: the current entry points must describe v4, not the historical v3 tree."""
from __future__ import annotations

import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def text(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


class TestCurrentDocsDescribeV4(unittest.TestCase):
    def test_fresh_clone_is_v4(self):
        doc = text("docs/FRESH_CLONE.md")
        self.assertIn("rework/formal-v4", doc)
        self.assertIn("test_control_plane_v4.py", doc)
        self.assertIn("be22bad9f3c29b06c46de4eedb83d6bd7b0d7af1", doc)
        self.assertIn("kb-musa-v4-evidence", doc)
        self.assertIn("1dcd7f8", doc)
        self.assertNotIn("rework/formal-v3", doc)
        self.assertNotIn("test_control_plane_v3.py", doc)

    def test_reproduce_is_v4(self):
        doc = text("docs/REPRODUCE.md")
        self.assertIn("rework/formal-v4", doc)
        self.assertIn("be22bad9f3c29b06c46de4eedb83d6bd7b0d7af1", doc)
        self.assertIn("de3c1efa054fdafebeb294c48aff91b4322029d1", doc)
        self.assertIn("604", doc)
        self.assertIn("592", doc)
        self.assertNotIn("test_control_plane_v3.py", doc)

    def test_evidence_release_is_v4(self):
        doc = text("docs/EVIDENCE_RELEASE.md")
        self.assertIn("kb-musa-v4", doc)
        self.assertIn("bcb7238", doc)
        self.assertIn("1dcd7f8", doc)
        self.assertIn("2,487", doc)
        self.assertIn(".child.json", doc)
        self.assertIn("batches/", doc)
        self.assertNotIn("protocol: `kb-musa-v3`", doc)

    def test_release_requirements_are_v4(self):
        doc = text("docs/RELEASE_REQUIREMENTS.md")
        self.assertIn("v4-rc", doc)
        self.assertIn("rework/formal-v4", doc)
        self.assertIn("kb-musa-v4-evidence", doc)
        self.assertIn("R5-05", doc)

    def test_environment_is_v4(self):
        doc = text("docs/ENVIRONMENT.md")
        self.assertIn("KB-MUSA v4", doc)
        self.assertIn("kb-musa-v4", doc)
        self.assertNotIn("conda create -n kb-musa-v3", doc)

    def test_kernel_tests_is_current(self):
        doc = text("docs/KERNEL_TESTS.md")
        self.assertIn("be22bad9f3c29b06c46de4eedb83d6bd7b0d7af1", doc)
        self.assertIn("kb-musa-v4", doc)
        self.assertNotIn("still the historical v3 report", doc)
        self.assertNotIn("a fresh MUSA window is required before any\nv4 memory-evidence claim", doc)

    def test_readme_and_dataset_card_are_v4(self):
        self.assertIn("v4-rc", text("README.md"))
        self.assertIn("kb-musa-v4", text("README.md"))
        self.assertIn("604", text("README.md"))
        self.assertIn("v4-rc", text("dataset_card.md"))
        self.assertIn("kb-musa-v4", text("dataset_card.md"))

    def test_ci_runs_v4_control_plane(self):
        doc = text(".github/workflows/ci.yml")
        self.assertIn("rework/formal-v4", doc)
        self.assertIn('pattern="test_control_plane_v4.py"', doc)
        self.assertNotIn('pattern="test_control_plane_v3.py"', doc)


if __name__ == "__main__":
    unittest.main()
