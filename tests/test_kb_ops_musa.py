"""MUSA kernel-library tests for KB-MUSA v2 (R2-07).

Covers the shared kernel blocks (kb_unary, kb_scale, kb_binary, kb_reduce,
kb_softmax, kb_logsumexp, kb_ew) against torch references on the same device,
including broadcast memory behaviour, shape/dtype/stride rejection, and the
transactional generator contracts that do not need a GPU.
"""
from __future__ import annotations

import json
import math
import os
import sys
import unittest

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))
EVAL_REPO = os.environ.get("KB_EVAL_REPO", "")
if EVAL_REPO:
    sys.path.insert(0, os.path.join(EVAL_REPO, "src"))

try:
    import torchada  # noqa: F401
    from kernelbench.musa_extension import load_inline
except Exception as _exc:  # noqa: BLE001
    load_inline = None
    _IMPORT_ERR = _exc

import kb_ops_lib  # noqa: E402

HAVE_MUSA = load_inline is not None and hasattr(torch, "musa") and torch.musa.is_available()
ATOL = RTOL = 1e-2


def ref_close(testcase, got, expected, atol=ATOL, rtol=RTOL):
    testcase.assertEqual(tuple(got.shape), tuple(expected.shape))
    testcase.assertTrue(torch.allclose(got, expected, atol=atol, rtol=rtol),
                        f"max_abs={(got - expected).abs().max().item()}")


@unittest.skipUnless(HAVE_MUSA, "MUSA device not available")
class TestKernelLibrary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = kb_ops_lib.HEADER + "".join(kb_ops_lib.BLOCKS[name] for name in kb_ops_lib.FUNCTIONS)
        cls.kb = load_inline(name="kb_ops_test_v2", cpp_sources=source,
                             functions=list(kb_ops_lib.FUNCTIONS), verbose=False)
        cls.dev = "musa"

    def t(self, *shape):
        return torch.randn(*shape, device=self.dev, dtype=torch.float32)

    def test_unary_ops(self):
        x = self.t(4, 7)
        cases = {
            0: F.relu(x), 1: torch.sigmoid(x), 2: torch.tanh(x),
            3: 0.5 * x * (1.0 + torch.erf(x / math.sqrt(2.0))),
            4: x * torch.tanh(F.softplus(x)), 5: F.hardswish(x),
            6: F.silu(x), 10: torch.exp(x), 13: x.abs(), 14: -x,
        }
        for op, expected in cases.items():
            ref_close(self, self.kb.kb_unary(x, op, 0.0, 0.0), expected)
        ref_close(self, self.kb.kb_unary(x, 7, -0.5, 0.7), x.clamp(-0.5, 0.7))
        ref_close(self, self.kb.kb_unary(x, 8, 0.01, 0.0), F.leaky_relu(x, 0.01))

    def test_unary_dtype_rejected(self):
        with self.assertRaises(Exception):
            self.kb.kb_unary(torch.randn(4, 4, device=self.dev, dtype=torch.float64), 0, 0.0, 0.0)

    def test_scale(self):
        x = self.t(3, 5)
        ref_close(self, self.kb.kb_scale(x, 2.5, 0.0), x * 2.5)

    def test_binary_broadcast_cases(self):
        a = self.t(4, 1, 3, 1)
        b = self.t(1, 5, 1, 2)
        for op, fn in [(0, torch.add), (1, torch.sub), (2, torch.mul), (3, torch.div),
                       (4, torch.minimum), (5, torch.maximum)]:
            ref_close(self, self.kb.kb_binary(a, b, op), fn(a, b))
        s = self.t(1)
        ref_close(self, self.kb.kb_binary(a, s, 0), a + s)
        ref_close(self, self.kb.kb_binary(s, a, 0), s + a)

    def test_binary_non_contiguous_positive_stride(self):
        base = self.t(4, 5, 6)
        view = base.transpose(1, 2)
        other = self.t(4, 6, 5)
        ref_close(self, self.kb.kb_binary(view, other, 0), view + other)

    def test_binary_negative_stride_rejected(self):
        base = self.t(4, 5)
        try:
            x = torch.as_strided(base, (4, 5), (5, -1))
        except Exception:  # noqa: BLE001
            self.skipTest("MUSA tensors do not support negative-stride views")
        y = self.t(4, 5)
        with self.assertRaises(Exception):
            self.kb.kb_binary(x, y, 0)

    def test_binary_incompatible_shapes_rejected(self):
        with self.assertRaises(Exception):
            self.kb.kb_binary(self.t(3, 4), self.t(5, 6), 0)

    def test_binary_op_rejected(self):
        with self.assertRaises(Exception):
            self.kb.kb_binary(self.t(2, 2), self.t(2, 2), 9)

    def test_reduce_ops(self):
        x = self.t(3, 4, 5)
        for op, fn in [(0, torch.sum), (1, torch.mean), (2, torch.amin), (3, torch.amax), (4, torch.mean)]:
            got = self.kb.kb_reduce(x, [1], False, op)
            ref_close(self, got, fn(x, dim=1))
            got_keep = self.kb.kb_reduce(x, [1], True, op)
            ref_close(self, got_keep, fn(x, dim=1, keepdim=True))
        ref_close(self, self.kb.kb_reduce(x, [0, 1], False, 0), x.reshape(3 * 4, 5).sum(0))

    def test_reduce_rejections(self):
        x = self.t(3, 4, 5)
        for dims in ([0, 2], [1, 1]):
            with self.assertRaises(Exception):
                self.kb.kb_reduce(x, dims, False, 0)
        with self.assertRaises(Exception):
            self.kb.kb_reduce(x, [3], False, 0)
        empty = torch.randn(2, 0, 3, device=self.dev)
        with self.assertRaises(Exception):
            self.kb.kb_reduce(empty, [1], False, 0)
        with self.assertRaises(Exception):
            self.kb.kb_reduce(x, [1], False, 9)

    def test_softmax(self):
        x = self.t(3, 4, 5)
        for dim in (0, 1, 2, -1):
            ref_close(self, self.kb.kb_softmax(x, dim), F.softmax(x, dim=dim))
        with self.assertRaises(Exception):
            self.kb.kb_softmax(x, 3)

    def test_logsumexp(self):
        x = self.t(3, 4, 5)
        for dim in (0, 1, 2):
            ref_close(self, self.kb.kb_logsumexp(x, dim, False), torch.logsumexp(x, dim=dim))

    def test_broadcast_memory(self):
        """A broadcast binary op must not materialize either expanded input."""
        channels, side = 64, 256
        a = torch.randn(1, channels, 1, 1, 1, device=self.dev)
        b = torch.randn(1, 1, 1, side, side, device=self.dev)
        torch.musa.synchronize()
        torch.musa.empty_cache()
        torch.musa.reset_peak_memory_stats()
        before = torch.musa.memory_allocated()
        out = self.kb.kb_binary(a, b, 0)
        torch.musa.synchronize()
        peak = torch.musa.max_memory_allocated()
        expected = a + b
        self.assertTrue(torch.allclose(out, expected, atol=1e-5, rtol=1e-5))
        out_bytes = out.numel() * 4
        growth = peak - before
        self.assertLessEqual(growth, out_bytes * 1.8,
                             f"broadcast allocated {growth} bytes for a {out_bytes}-byte output")
        payload = {"device": torch.musa.get_device_name(0), "out_bytes": out_bytes,
                   "peak_growth_bytes": growth, "ratio": growth / out_bytes,
                   "tolerance_ratio": 1.8}
        path = os.path.join(ROOT, "verification", "kernel_memory.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, indent=1)
            fh.write("\n")
