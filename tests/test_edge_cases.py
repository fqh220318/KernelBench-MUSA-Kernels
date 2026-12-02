"""CPU-only checks for the explicit boundary input profiles."""
import types
import unittest

import torch

from kernelbench.edge_cases import build_boundary_cases


class BoundaryCaseTests(unittest.TestCase):
    def test_relu_profile_covers_finite_and_nonfinite_edges(self):
        cases = build_boundary_cases(1, 19, torch, torch.device("cpu"))
        self.assertEqual([case["name"] for case in cases], [
            "negative_zero_positive", "all_negative", "all_zero", "nan_and_infinity"
        ])
        self.assertTrue(torch.isnan(cases[-1]["inputs"][0][0, 0]))
        self.assertTrue(torch.isinf(cases[-1]["inputs"][0][0, 1]))

    def test_l2_profile_uses_model_feature_width(self):
        model = types.SimpleNamespace(
            gemm=types.SimpleNamespace(in_features=5),
        )
        cases = build_boundary_cases(2, 12, torch, torch.device("cpu"), model)
        self.assertEqual(len(cases), 1)
        self.assertEqual(tuple(cases[0]["inputs"][0].shape), (2, 5))
        self.assertEqual(build_boundary_cases(3, 1, torch, torch.device("cpu")), [])


if __name__ == "__main__":
    unittest.main()
