"""CPU utility tests for candidate comparison, call counting, and audit gating."""
import tempfile
import types
import unittest
from pathlib import Path

import torch

from kernelbench.candidate_eval import verify_reference_record
from kernelbench.candidate_worker import CandidateEvaluationError, ExtensionProxy, compare_trees, tree_equal


class CandidateWorkerUtilityTests(unittest.TestCase):
    def test_tensor_tree_comparison_and_nan_rejection(self):
        reference = (torch.tensor([1.0, 2.0]), {"index": torch.tensor([3], dtype=torch.int64)})
        candidate = (torch.tensor([1.00001, 2.0]), {"index": torch.tensor([3], dtype=torch.int64)})
        correct, stats = compare_trees(reference, candidate, torch, atol=1e-3, rtol=1e-3)
        self.assertTrue(correct)
        self.assertGreater(stats["max_abs_error"], 0)
        self.assertTrue(tree_equal(reference, reference, torch))
        nonfinite_ref = torch.tensor([float("nan"), float("inf"), float("-inf"), 1.0])
        nonfinite_same = torch.tensor([float("nan"), float("inf"), float("-inf"), 1.00001])
        allowed, _ = compare_trees(nonfinite_ref, nonfinite_same, torch, 1e-3, 1e-3,
                                   allow_nonfinite=True)
        self.assertTrue(allowed)
        nonfinite_wrong_sign = torch.tensor([float("nan"), float("-inf"), float("-inf"), 1.0])
        rejected, _ = compare_trees(nonfinite_ref, nonfinite_wrong_sign, torch, 1e-3, 1e-3,
                                    allow_nonfinite=True)
        self.assertFalse(rejected)
        with self.assertRaisesRegex(CandidateEvaluationError, "Non-finite"):
            from kernelbench.candidate_worker import _assert_outputs
            _assert_outputs(reference[0], torch.tensor([float("nan"), 2.0]), torch, torch.device("cpu"), 1e-3, 1e-3)

    def test_extension_proxy_counts_real_calls(self):
        module = types.SimpleNamespace(relu=lambda value: value + 1)
        proxy = ExtensionProxy(module, ["relu"])
        self.assertEqual(proxy.relu(2), 3)
        self.assertEqual(proxy.counts(), {"relu": 1})
        with self.assertRaises(AttributeError):
            proxy.other(2)

    def test_reference_audit_must_be_complete_supported_and_hash_matched(self):
        source_hash = "a" * 64
        record = {"level": 1, "problem_id": 19, "source_sha256": source_hash,
                  "status": "supported", "fallback_check": {"status": "no_observed_cpu_fallback"}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(__import__("json").dumps({"complete": True, "results": [record]}))
            matched, digest = verify_reference_record(path, 1, 19, source_hash)
            self.assertEqual(matched["status"], "supported")
            self.assertEqual(len(digest), 64)
            record["status"] = "unsupported"
            path.write_text(__import__("json").dumps({"complete": True, "results": [record]}))
            with self.assertRaisesRegex(ValueError, "only supported"):
                verify_reference_record(path, 1, 19, source_hash)


if __name__ == "__main__":
    unittest.main()
