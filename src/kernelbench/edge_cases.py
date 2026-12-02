"""Small finite boundary inputs for candidate correctness checks.

These cases are deliberately separate from the official task input factories.
They never contribute Event timing or speedup; they only exercise edge values.
"""
from __future__ import annotations


def build_boundary_cases(level: int, problem_id: int, torch, device, reference_model=None):
    if (level, problem_id) == (1, 19):
        values = [-3.0, -1.0, -0.0, 0.0, 1.0, 3.0, 1.0e-6, 1.0e6]
        return [
            {"name": "negative_zero_positive",
             "inputs": [torch.tensor([values], dtype=torch.float32, device=device)]},
            {"name": "all_negative",
             "inputs": [torch.full((2, 17), -2.5, dtype=torch.float32, device=device)]},
            {"name": "all_zero",
             "inputs": [torch.zeros((3, 19), dtype=torch.float32, device=device)]},
            {"name": "nan_and_infinity",
             "inputs": [torch.tensor([[float("nan"), float("inf"), float("-inf"), 0.0]],
                                      dtype=torch.float32, device=device)]},
        ]
    if (level, problem_id) == (2, 12):
        features = int(getattr(getattr(reference_model, "gemm", None), "in_features", 8192))
        x = torch.zeros((2, features), dtype=torch.float32, device=device)
        x[0, 0] = -1.0
        x[0, 1] = 1.0
        x[0, 2] = 1.0e-6
        x[0, 3] = 1.0e3
        x[1, 0] = -1.0e3
        x[1, 1] = 0.0
        return [{"name": "mixed_zero_signed_extremes", "inputs": [x]}]
    return []
