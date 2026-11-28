"""Kernel-library, generator-contract and evidence tests for KB-MUSA (R3-05).

CPU-runnable tests cover:

- the ``_KBUnary`` inplace template (alias, mutation and non-inplace behaviour);
- ``_kb_patch`` handling of ``nn.ReLU(inplace=True)`` and ``nn.GELU(approximate=...)``;
- the AST rewrite rules for inline ``F.relu``/``F.gelu`` calls (inplace and
  ``approximate`` modes that must keep the torch call);
- the ``_SlowMHA`` support/rejection matrix against ``torch.nn.MultiheadAttention``;
- the generator CLI contracts (required source dir, nonzero exits, atomic writes);
- the checked-in ``verification/kernel_memory.json`` evidence schema/arithmetic;
- the checked-in ``release/families.json`` 250-position coverage, the
  ``kb_logsumexp`` source-level dim-check contract, and the numeric-report
  seven-column/fallback contract.

Tests that need the MUSA device live in :class:`TestKernelLibrary` and are
skipped unless a MUSA device is available.  Set ``KB_TEST_CPU_ONLY=1`` to run
the CPU-only subset without importing ``torchada`` or probing the device.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import unittest
import uuid
from datetime import datetime, timezone

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))
EVAL_REPO = os.environ.get("KB_EVAL_REPO", "")
if EVAL_REPO:
    sys.path.insert(0, os.path.join(EVAL_REPO, "src"))

CPU_ONLY = os.environ.get("KB_TEST_CPU_ONLY") == "1"
if CPU_ONLY:
    # Do not import torchada / kernelbench in a CPU-only window: a plain
    # `import torchada` followed by `torch.musa.is_available()` is a device probe.
    load_inline = None
    _IMPORT_ERR = RuntimeError("KB_TEST_CPU_ONLY=1")
else:
    try:
        import torchada  # noqa: F401
        from kernelbench.musa_extension import load_inline
    except Exception as _exc:  # noqa: BLE001
        load_inline = None
        _IMPORT_ERR = _exc

import gen_l3  # noqa: E402
import kb_ops_lib  # noqa: E402

HAVE_MUSA = (not CPU_ONLY) and load_inline is not None and hasattr(torch, "musa") \
    and torch.musa.is_available()
ATOL = RTOL = 1e-2

GEN_L3 = os.path.join(ROOT, "tools", "gen_l3.py")
GEN_L2 = os.path.join(ROOT, "tools", "gen_l2_ops.py")
MEMORY_JSON = os.path.join(ROOT, "verification", "kernel_memory.json")
KERNEL_TESTS_DOC = os.path.join(ROOT, "docs", "KERNEL_TESTS.md")
FAMILIES_JSON = os.path.join(ROOT, "release", "families.json")
NUMERIC_REPORT = os.path.join(ROOT, "tools", "numeric_report.py")
CONTRACT_JSON = os.path.join(ROOT, "release", "correctness_contract.json")
ALLOWED_FAMILIES = ("convolution", "matmul", "normalization", "softmax_attention",
                    "recurrent", "reduction", "pooling", "elementwise")


def ref_close(testcase, got, expected, atol=ATOL, rtol=RTOL):
    testcase.assertEqual(tuple(got.shape), tuple(expected.shape))
    testcase.assertTrue(torch.allclose(got, expected, atol=atol, rtol=rtol),
                        f"max_abs={(got - expected).abs().max().item()}")


def _load_kernel_helper(kb):
    """Instantiate the generator's KERNEL_HELPER template with a given _KB object."""
    ns = {"torch": torch, "nn": nn, "_KB": kb}
    exec(compile(gen_l3.KERNEL_HELPER, "<gen_l3.KERNEL_HELPER>", "exec"), ns)
    return ns


def _load_slow_mha(softmax_expr, kb=None):
    src = gen_l3.SLOW_MHA_TMPL.replace("__SOFTMAX__", softmax_expr)
    ns = {"torch": torch, "nn": nn}
    if kb is not None:
        ns["_KB"] = kb
    exec(compile(src, "<gen_l3.SLOW_MHA_TMPL>", "exec"), ns)
    return ns["_SlowMHA"]


class _StubKB:
    """Pure-torch stand-in for the inline extension used by the CPU template tests."""

    @staticmethod
    def kb_unary(x, op, p0=0.0, p1=0.0):
        table = {0: F.relu, 1: torch.sigmoid, 2: torch.tanh, 3: F.gelu,
                 5: F.hardswish, 6: F.silu}
        if op not in table:
            raise AssertionError(f"stub kb_unary does not implement op {op}")
        return table[op](x)


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head():
    try:
        out = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"],
                             check=True, capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=30)
        return out.stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def _run_generator(script, args, timeout=300):
    env = os.environ.copy()
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run([sys.executable, script] + args, cwd=ROOT, env=env,
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout)


def _write_json(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, ensure_ascii=False, allow_nan=False, indent=1)
        fh.write("\n")


def _copy_text(source, target):
    with open(source, encoding="utf-8") as fh:
        text = fh.read()
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def _files_under(root):
    out = []
    for base, _dirs, files in os.walk(root):
        for name in files:
            out.append(os.path.relpath(os.path.join(base, name), root))
    return sorted(out)


# ---------------------------------------------------------------------------
# CPU: _KBUnary inplace template and _kb_patch decisions
# ---------------------------------------------------------------------------
class TestKBUnaryTemplate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = _load_kernel_helper(_StubKB())
        cls.KBUnary = cls.ns["_KBUnary"]
        cls.patch = staticmethod(cls.ns["_kb_patch"])

    def test_inplace_aliases_and_mutates_input(self):
        x = torch.linspace(-2.0, 2.0, 20).reshape(4, 5)
        before = x.clone()
        module = self.KBUnary(0, inplace=True)
        out = module(x)
        self.assertIs(out, x, "inplace activation must return the input object")
        self.assertTrue(torch.equal(x, F.relu(before)))
        self.assertFalse(torch.equal(x, before), "input must be mutated in place")
        self.assertTrue(torch.equal(before, torch.linspace(-2.0, 2.0, 20).reshape(4, 5)))

    def test_out_of_place_returns_new_tensor(self):
        x = torch.linspace(-2.0, 2.0, 20).reshape(4, 5)
        before = x.clone()
        out = self.KBUnary(0, inplace=False)(x)
        self.assertIsNot(out, x)
        self.assertTrue(torch.equal(x, before), "out-of-place path must not mutate the input")
        self.assertTrue(torch.equal(out, F.relu(before)))

    def test_functional_inplace_helper_aliases(self):
        helper = self.ns["_kb_unary_inplace"]
        x = torch.linspace(-2.0, 2.0, 20).reshape(4, 5)
        before = x.clone()
        out = helper(x, 0)
        self.assertIs(out, x)
        self.assertTrue(torch.equal(x, F.relu(before)))

    def test_patch_records_inplace_flag(self):
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.relu = nn.ReLU(inplace=True)
                self.relu_plain = nn.ReLU()
                self.relu6 = nn.ReLU6(inplace=True)
                self.leaky = nn.LeakyReLU(0.2, inplace=True)
                self.silu = nn.SiLU(inplace=True)
                self.hardswish = nn.Hardswish(inplace=True)

        net = Net()
        self.patch(net)
        for name, op in [("relu", 0), ("relu_plain", 0), ("relu6", 7),
                         ("leaky", 8), ("silu", 6), ("hardswish", 5)]:
            mod = getattr(net, name)
            self.assertIsInstance(mod, self.KBUnary, name)
            self.assertEqual(mod.op, op, name)
        self.assertTrue(net.relu.inplace)
        self.assertFalse(net.relu_plain.inplace)
        self.assertTrue(net.relu6.inplace)
        self.assertTrue(net.leaky.inplace)
        self.assertTrue(net.silu.inplace)
        self.assertTrue(net.hardswish.inplace)

    def test_patch_nested_children(self):
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.block = nn.Sequential(nn.ReLU(inplace=True), nn.Sigmoid())

        net = Net()
        self.patch(net)
        self.assertIsInstance(net.block[0], self.KBUnary)
        self.assertTrue(net.block[0].inplace)
        self.assertIsInstance(net.block[1], self.KBUnary)
        self.assertEqual(net.block[1].op, 1)

    def test_patch_keeps_tanh_gelu_module(self):
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.exact = nn.GELU()
                self.explicit_none = nn.GELU(approximate="none")
                self.tanh = nn.GELU(approximate="tanh")

        net = Net()
        tanh_module = net.tanh
        self.patch(net)
        self.assertIsInstance(net.exact, self.KBUnary)
        self.assertIsInstance(net.explicit_none, self.KBUnary)
        self.assertIs(net.tanh, tanh_module, "nn.GELU(approximate='tanh') must not be replaced")
        self.assertEqual(net.tanh.approximate, "tanh")


class TestFunctionalRewrite(unittest.TestCase):
    def _rewrite(self, body):
        src = "import torch\nimport torch.nn.functional as F\n\n\ndef f(x):\n" + body
        out, used = gen_l3.rewrite_calls(src)
        ast.parse(out)  # rewritten source must stay syntactically valid
        return out, used

    def test_relu_out_of_place(self):
        out, used = self._rewrite("    return F.relu(x)\n")
        self.assertIn("_KB.kb_unary(x, 0, 0.0, 0.0)", out)
        self.assertIn("kb_unary", used)

    def test_relu_inplace_name(self):
        out, _ = self._rewrite("    return F.relu(x, inplace=True)\n")
        self.assertIn("_kb_unary_inplace(x, 0, 0.0, 0.0)", out)
        self.assertNotIn("_KB.kb_unary(x", out)

    def test_relu_inplace_attribute(self):
        out, _ = self._rewrite("    return F.relu(self.x, inplace=True)\n")
        self.assertIn("_kb_unary_inplace(self.x, 0, 0.0, 0.0)", out)

    def test_relu_inplace_rvalue_keeps_torch_call(self):
        out, _ = self._rewrite("    return F.relu(x[0], inplace=True)\n")
        self.assertIn("F.relu(x[0], inplace=True)", out)
        self.assertNotIn("_kb_unary_inplace", out)

    def test_relu_dynamic_inplace_keeps_torch_call(self):
        out, _ = self._rewrite("    return F.relu(x, inplace=flag)\n")
        self.assertIn("F.relu(x, inplace=flag)", out)
        self.assertNotIn("_kb_unary_inplace", out)

    def test_relu_inplace_false_is_rewritten_out_of_place(self):
        out, _ = self._rewrite("    return F.relu(x, inplace=False)\n")
        self.assertIn("_KB.kb_unary(x, 0, 0.0, 0.0)", out)
        self.assertNotIn("_kb_unary_inplace", out)

    def test_gelu_default_and_none_are_rewritten(self):
        for call in ("F.gelu(x)", "F.gelu(x, approximate='none')"):
            out, _ = self._rewrite(f"    return {call}\n")
            self.assertIn("_KB.kb_unary(x, 3, 0.0, 0.0)", out, call)

    def test_gelu_tanh_keyword_kept(self):
        out, used = self._rewrite("    return F.gelu(x, approximate='tanh')\n")
        self.assertIn("F.gelu(x, approximate='tanh')", out)
        self.assertNotIn("_KB.kb_unary", out)
        self.assertEqual(used, set())

    def test_gelu_tanh_positional_kept(self):
        out, _ = self._rewrite("    return F.gelu(x, 'tanh')\n")
        self.assertIn("F.gelu(x, 'tanh')", out)
        self.assertNotIn("_KB.kb_unary", out)

    def test_gelu_dynamic_approximate_kept(self):
        out, _ = self._rewrite("    return F.gelu(x, approximate=approx)\n")
        self.assertIn("F.gelu(x, approximate=approx)", out)
        self.assertNotIn("_KB.kb_unary", out)


# ---------------------------------------------------------------------------
# CPU: _SlowMHA support/rejection matrix against torch.nn.MultiheadAttention
# ---------------------------------------------------------------------------
class TestSlowMHA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.Slow = _load_slow_mha("torch.softmax(scores, dim=-1)")

    def setUp(self):
        torch.manual_seed(20261128)

    def _pair(self, batch_first=True, seq=5, src=5, batch=2, **mha_kw):
        mha = nn.MultiheadAttention(8, 2, batch_first=batch_first, dropout=0.0, **mha_kw)
        mha.eval()
        q = torch.randn(batch, seq, 8) if batch_first else torch.randn(seq, batch, 8)
        kv = torch.randn(batch, src, 8) if batch_first else torch.randn(src, batch, 8)
        return mha, q, kv

    def _assert_close(self, got, expected, atol=1e-5, rtol=1e-5):
        self.assertEqual(tuple(got.shape), tuple(expected.shape))
        self.assertTrue(torch.allclose(got, expected, atol=atol, rtol=rtol),
                        f"max_abs={(got - expected).abs().max().item()}")

    def test_self_attention_batch_first_need_weights(self):
        mha, q, _ = self._pair()
        with torch.no_grad():
            ref_out, ref_w = mha(q, q, q, need_weights=True, average_attn_weights=True)
            out, weights = self.Slow(mha).eval()(q, need_weights=True, average_attn_weights=True)
        self._assert_close(out, ref_out)
        self._assert_close(weights, ref_w)

    def test_self_attention_seq_first_no_weights(self):
        mha, q, _ = self._pair(batch_first=False)
        with torch.no_grad():
            ref_out, ref_w = mha(q, q, q, need_weights=False)
            out, weights = self.Slow(mha).eval()(q, need_weights=False)
        self._assert_close(out, ref_out)
        self.assertIsNone(ref_w)
        self.assertIsNone(weights)

    def test_average_attn_weights_false(self):
        mha, q, _ = self._pair()
        with torch.no_grad():
            ref_out, ref_w = mha(q, q, q, need_weights=True, average_attn_weights=False)
            out, weights = self.Slow(mha).eval()(q, need_weights=True, average_attn_weights=False)
        self._assert_close(out, ref_out)
        self._assert_close(weights, ref_w)
        self.assertEqual(tuple(weights.shape), (2, 2, 5, 5))

    def test_bool_attn_mask(self):
        mha, q, _ = self._pair()
        mask = torch.zeros(5, 5, dtype=torch.bool)
        mask[:, 4] = True
        with torch.no_grad():
            ref_out, _ = mha(q, q, q, attn_mask=mask)
            out, _ = self.Slow(mha).eval()(q, attn_mask=mask)
        self._assert_close(out, ref_out)

    def test_float_attn_mask(self):
        mha, q, _ = self._pair(batch_first=False)
        mask = torch.randn(5, 5)
        with torch.no_grad():
            ref_out, _ = mha(q, q, q, attn_mask=mask)
            out, _ = self.Slow(mha).eval()(q, attn_mask=mask)
        self._assert_close(out, ref_out)

    def test_key_padding_mask(self):
        mha, q, _ = self._pair()
        kpm = torch.zeros(2, 5, dtype=torch.bool)
        kpm[0, -1] = True
        with torch.no_grad():
            ref_out, _ = mha(q, q, q, key_padding_mask=kpm)
            out, _ = self.Slow(mha).eval()(q, key_padding_mask=kpm)
        self._assert_close(out, ref_out)

    def test_cross_attention_rejected(self):
        mha, q, kv = self._pair()
        with self.assertRaisesRegex(NotImplementedError, "cross-attention"):
            self.Slow(mha).eval()(q, kv, kv)

    def test_value_mismatch_rejected(self):
        """key=q but value=other must not be silently treated as self-attention."""
        mha, q, kv = self._pair(seq=5, src=5)
        with self.assertRaisesRegex(NotImplementedError, "cross-attention"):
            self.Slow(mha).eval()(q, q, kv)

    def test_is_causal_rejected(self):
        mha, q, _ = self._pair()
        with self.assertRaisesRegex(NotImplementedError, "is_causal"):
            self.Slow(mha).eval()(q, is_causal=True)

    def test_bias_kv_rejected(self):
        mha, q, _ = self._pair(add_bias_kv=True)
        with self.assertRaisesRegex(NotImplementedError, "bias_k/bias_v"):
            self.Slow(mha).eval()(q)

    def test_add_zero_attn_rejected(self):
        mha, q, _ = self._pair(add_zero_attn=True)
        with self.assertRaisesRegex(NotImplementedError, "add_zero_attn"):
            self.Slow(mha).eval()(q)

    def test_3d_attn_mask_rejected(self):
        mha, q, _ = self._pair()
        mask = torch.zeros(4, 5, 5, dtype=torch.bool)
        with self.assertRaisesRegex(NotImplementedError, "3D attn_mask"):
            self.Slow(mha).eval()(q, attn_mask=mask)

    def test_kdim_vdim_rejected(self):
        mha, q, _ = self._pair(kdim=16, vdim=16)
        with self.assertRaisesRegex(NotImplementedError, "kdim/vdim"):
            self.Slow(mha).eval()(q)


# ---------------------------------------------------------------------------
# CPU: generator CLI contracts / atomic writes
# ---------------------------------------------------------------------------
class TestGeneratorContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = self.tmp.name

    def _src_dir(self, name="src"):
        path = os.path.join(self.root, name)
        os.makedirs(path)
        return path

    def _write(self, path, text):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)

    def test_gen_l3_requires_level3_dir(self):
        out = os.path.join(self.root, "out")
        res = _run_generator(GEN_L3, ["--out-root", out])
        self.assertEqual(res.returncode, 2)
        self.assertIn("required", res.stderr)
        self.assertFalse(os.path.exists(out))

    def test_gen_l2_requires_level2_dir(self):
        out = os.path.join(self.root, "out")
        res = _run_generator(GEN_L2, ["--out-root", out, "--ids", "1"])
        self.assertEqual(res.returncode, 2)
        self.assertIn("required", res.stderr)
        self.assertFalse(os.path.exists(out))

    def test_gen_l3_missing_source_dir(self):
        out = os.path.join(self.root, "out")
        res = _run_generator(GEN_L3, ["--level3-dir", os.path.join(self.root, "nope"),
                                      "--out-root", out])
        self.assertEqual(res.returncode, 2)
        self.assertIn("not a directory", res.stderr)

    def test_gen_l3_unknown_ids(self):
        src = self._src_dir()
        self._write(os.path.join(src, "001_Tiny.py"), "import torch\n")
        res = _run_generator(GEN_L3, ["--level3-dir", src,
                                      "--out-root", os.path.join(self.root, "out"),
                                      "--ids", "7"])
        self.assertEqual(res.returncode, 2)
        self.assertIn("not present", res.stderr)

    def test_gen_l3_out_root_is_file(self):
        src = self._src_dir()
        self._write(os.path.join(src, "001_Tiny.py"), "import torch\n")
        out = os.path.join(self.root, "out")
        self._write(out, "sentinel\n")
        res = _run_generator(GEN_L3, ["--level3-dir", src, "--out-root", out])
        self.assertEqual(res.returncode, 2)
        with open(out, encoding="utf-8") as fh:
            self.assertEqual(fh.read(), "sentinel\n")

    def test_gen_l3_failure_writes_nothing(self):
        src = self._src_dir()
        self._write(os.path.join(src, "001_NoModel.py"), "VALUE = 1\n")
        out = os.path.join(self.root, "out")
        res = _run_generator(GEN_L3, ["--level3-dir", src, "--out-root", out])
        self.assertEqual(res.returncode, 1)
        self.assertIn("no output files were written", res.stderr)
        self.assertEqual(_files_under(out), [])

    def test_gen_l3_success_atomic_and_inplace_template(self):
        src = self._src_dir()
        self._write(os.path.join(src, "001_Tiny.py"), (
            "import torch\nimport torch.nn as nn\n\n"
            "class Model(nn.Module):\n"
            "    def __init__(self):\n"
            "        super().__init__()\n"
            "        self.relu = nn.ReLU(inplace=True)\n"
            "        self.tanh_gelu = nn.GELU(approximate='tanh')\n"
            "        self.exact_gelu = nn.GELU()\n"
            "    def forward(self, x):\n"
            "        x = self.relu(x)\n"
            "        x = self.exact_gelu(x)\n"
            "        return self.tanh_gelu(x)\n"))
        out = os.path.join(self.root, "out")
        res = _run_generator(GEN_L3, ["--level3-dir", src, "--out-root", out])
        self.assertEqual(res.returncode, 0, res.stderr)
        generated = os.path.join(out, "problem_001", "model_new.py")
        self.assertTrue(os.path.isfile(generated))
        with open(generated, encoding="utf-8") as fh:
            text = fh.read()
        ast.parse(text)
        self.assertIn('inplace=getattr(child, "inplace", False)', text)
        self.assertIn("x.copy_(out)", text)
        self.assertIn('if getattr(child, "approximate", "none") == "none":', text)
        self.assertIn("def _kb_unary_inplace", text)
        with open(os.path.join(out, "gen_report.json"), encoding="utf-8") as fh:
            report = json.load(fh)
        self.assertEqual(report[0]["status"], "ok")
        leftovers = [p for p in _files_under(out) if os.path.basename(p).startswith(".gen_l3-")]
        self.assertEqual(leftovers, [])

    def test_gen_l2_missing_source_writes_nothing(self):
        src = self._src_dir()
        self._write(os.path.join(src, "001_Tiny.py"), "VALUE = 1\n")
        out = os.path.join(self.root, "out")
        res = _run_generator(GEN_L2, ["--level2-dir", src, "--out-root", out, "--ids", "999"])
        self.assertEqual(res.returncode, 1)
        self.assertIn("source file not found", res.stderr)
        self.assertEqual(_files_under(out), [])

    def test_gen_l2_inplace_success(self):
        src = self._src_dir()
        self._write(os.path.join(src, "001_Tiny.py"), (
            "import torch\nimport torch.nn as nn\n\n"
            "class Model(nn.Module):\n"
            "    def __init__(self):\n"
            "        super().__init__()\n"
            "        self.relu = nn.ReLU(inplace=True)\n"
            "    def forward(self, x):\n"
            "        x = self.relu(x)\n"
            "        return x\n"))
        out = os.path.join(self.root, "out")
        res = _run_generator(GEN_L2, ["--level2-dir", src, "--out-root", out, "--ids", "1"])
        self.assertEqual(res.returncode, 0, res.stderr)
        with open(os.path.join(out, "problem_001", "model_new.py"), encoding="utf-8") as fh:
            text = fh.read()
        ast.parse(text)
        self.assertIn("_KB.kb_unary(x, 0", text)
        self.assertRegex(text, r"x\.copy_\(_t\d+\)")
        leftovers = [p for p in _files_under(out) if os.path.basename(p).startswith(".gen_l2_ops-")]
        self.assertEqual(leftovers, [])

    def test_gen_l2_tanh_gelu_and_functional_inplace_kept(self):
        src = self._src_dir()
        self._write(os.path.join(src, "001_Tiny.py"), (
            "import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n\n"
            "class Model(nn.Module):\n"
            "    def __init__(self):\n"
            "        super().__init__()\n"
            "        self.relu = nn.ReLU()\n"
            "        self.gelu = nn.GELU(approximate='tanh')\n"
            "    def forward(self, x):\n"
            "        x = self.relu(x)\n"
            "        y = F.relu(x, inplace=True)\n"
            "        return self.gelu(y)\n"))
        out = os.path.join(self.root, "out")
        res = _run_generator(GEN_L2, ["--level2-dir", src, "--out-root", out, "--ids", "1"])
        self.assertEqual(res.returncode, 0, res.stderr)
        with open(os.path.join(out, "problem_001", "model_new.py"), encoding="utf-8") as fh:
            text = fh.read()
        ast.parse(text)
        self.assertIn("self.gelu(", text)
        self.assertNotIn("_KB.kb_unary(x, 3", text)
        self.assertIn("F.relu(x, inplace=True)", text)


# ---------------------------------------------------------------------------
# CPU: checked-in evidence schema and documentation arithmetic
# ---------------------------------------------------------------------------
class TestKernelMemoryEvidence(unittest.TestCase):
    REQUIRED = ("schema", "test", "status", "run_id", "device", "inputs", "output",
                "theoretical_bytes", "tolerance_ratio", "protocol", "tool_sha256",
                "code_sha", "environment", "raw_log")

    @classmethod
    def setUpClass(cls):
        with open(MEMORY_JSON, encoding="utf-8") as fh:
            cls.evidence = json.load(fh)

    def test_schema_has_required_fields(self):
        for key in self.REQUIRED:
            self.assertIn(key, self.evidence, key)
        self.assertEqual(self.evidence["inputs"]["a"]["shape"], [1, 64, 1, 1, 1])
        self.assertEqual(self.evidence["inputs"]["b"]["shape"], [1, 1, 1, 256, 256])
        self.assertEqual(self.evidence["output"]["shape"], [1, 64, 1, 256, 256])
        self.assertEqual(self.evidence["output"]["dtype"], "float32")
        self.assertEqual(self.evidence["inputs"]["a"]["dtype"], "float32")

    def test_theoretical_bytes_is_16777216(self):
        out_shape = self.evidence["output"]["shape"]
        self.assertEqual(len(out_shape), 5)
        self.assertEqual(out_shape, [1, 64, 1, 256, 256])
        self.assertEqual(math.prod(out_shape) * 4, 16777216)
        self.assertEqual(math.prod(out_shape) * 4, self.evidence["theoretical_bytes"])
        self.assertGreater(self.evidence["protocol"]["warmup_iterations"], 0)
        self.assertGreater(self.evidence["protocol"]["measured_iterations"], 0)
        self.assertIn("synchronize", self.evidence["protocol"]["sync"])
        self.assertIn("max_memory_allocated", self.evidence["protocol"]["measurement"])

    def test_status_is_measured_or_pending(self):
        self.assertIn(self.evidence["status"], ("measured", "hardware_pending"))
        if self.evidence["status"] == "hardware_pending":
            self.assertIsNone(self.evidence["measurement"])
            self.assertIsNone(self.evidence["run_id"])
        else:
            self.assertIsNotNone(self.evidence["run_id"])
            self.assertIsInstance(self.evidence["raw_log"], list)
            self.assertTrue(self.evidence["raw_log"])

    def test_tool_and_code_hashes_are_hex(self):
        for key, value in self.evidence["tool_sha256"].items():
            self.assertRegex(value, r"^[0-9a-f]{64}$", key)
        head = self.evidence["code_sha"].get("git_head")
        self.assertTrue(head is None or re.fullmatch(r"[0-9a-f]{7,40}", head), head)

    def test_docs_byte_arithmetic_corrected(self):
        with open(KERNEL_TESTS_DOC, encoding="utf-8") as fh:
            text = fh.read()
        out_shape = self.evidence["output"]["shape"]
        self.assertEqual(out_shape, [1, 64, 1, 256, 256])
        shape_text = "[" + ", ".join(str(v) for v in out_shape) + "]"
        self.assertIn(shape_text, text)
        self.assertIn("1 * 64 * 1 * 256 * 256 * 4", text)
        self.assertIn("16,777,216", text)
        self.assertIn("warmup", text.lower())
        self.assertIn("run_id", text)
        self.assertEqual(self.evidence["status"], "measured")
        self.assertNotIn("Current status: **`hardware_pending`**", text)


# ---------------------------------------------------------------------------
# CPU: kernel-source contracts, family mapping and numeric-report formatting
# ---------------------------------------------------------------------------
class TestKernelLibrarySourceContract(unittest.TestCase):
    def test_logsumexp_checks_range_before_size_vector(self):
        source = kb_ops_lib.BLOCKS["kb_logsumexp"]
        check_at = source.index('TORCH_CHECK(d >= 0 && d < nd, "kb_logsumexp: dim out of range");')
        size_at = source.index("long long pre = 1, n = s[d], post = 1;")
        self.assertLess(check_at, size_at,
                        "kb_logsumexp must reject out-of-range dims before s[d]")
        self.assertIn("if (nd == 0)", source)
        self.assertIn('TORCH_CHECK(dim == 0 || dim == -1,', source)
        self.assertIn("if (n == 0)", source)
        self.assertIn("torch::full", source)
        self.assertIn("pre * post == 0", source)


class TestFamiliesAndNumericReport(unittest.TestCase):
    """CPU checks for release/families.json and tools/numeric_report.py."""

    @staticmethod
    def _family_entries():
        with open(FAMILIES_JSON, encoding="utf-8") as fh:
            return json.load(fh)

    def _make_root(self, families=None, cells=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = tmp.name
        os.makedirs(os.path.join(root, "release"), exist_ok=True)
        _copy_text(CONTRACT_JSON, os.path.join(root, "release", "correctness_contract.json"))
        if families is None:
            _copy_text(FAMILIES_JSON, os.path.join(root, "release", "families.json"))
        else:
            _write_json(os.path.join(root, "release", "families.json"), families)
        evidence = os.path.join(root, "evidence")
        cells = cells or [
            {"cell_id": "1-001-primary-s0-none-cpu_fp32", "run_id": "1" * 32,
             "level": 1, "problem_id": 1, "seed": 0,
             "result": "candidate_correctness_pass", "max_abs_diff": 2.0,
             "relative_error": 0.001, "reference_abs_scale": 1000.0,
             "min_tolerance_margin": 5.0},
            {"cell_id": "2-001-primary-s0-none-cpu_fp32", "run_id": "2" * 32,
             "level": 2, "problem_id": 1, "seed": 0,
             "result": "candidate_correctness_mismatch", "max_abs_diff": 0.5,
             "relative_error": 0.1, "reference_abs_scale": 5.0,
             "min_tolerance_margin": -1.0, "reason": "synthetic mismatch"},
        ]
        selection = {"schema": "kb_musa_evidence_selection/4.0.0",
                     "protocol_version": "kb-musa-v4", "cells": []}
        for cell in cells:
            record = dict(cell)
            record["worst_error"] = {
                "output_index": 0, "flat_index": 0, "reference_value": 1.0,
                "candidate_value": 1.0, "abs_diff": 0.0,
                "local_reference_abs": 1.0, "tolerance": 1.0,
                "min_tolerance_margin": record.pop("min_tolerance_margin"),
            }
            rel = "runs/%s/record.json" % record["run_id"]
            _write_json(os.path.join(evidence, rel), record)
            selection["cells"].append({"cell_id": record["cell_id"],
                                       "run_id": record["run_id"],
                                       "record_path": rel})
        _write_json(os.path.join(evidence, "EVIDENCE_SELECTION.json"), selection)
        return root, evidence

    @staticmethod
    def _run_report(root, evidence, json_out, md_out):
        return subprocess.run(
            [sys.executable, NUMERIC_REPORT, "--root", root,
             "--evidence-root", evidence, "--json-out", json_out, "--md-out", md_out],
            cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=300)

    def test_families_file_covers_all_250_positions(self):
        data = self._family_entries()
        self.assertEqual(data["schema"], "kb_musa_families/4.0.0")
        self.assertEqual(data["protocol_version"], "kb-musa-v4")
        entries = data["entries"]
        self.assertEqual(len(entries), 250)
        keys = set()
        families = set()
        for entry in entries:
            self.assertEqual(set(entry), {"level", "problem_id", "family"})
            key = (entry["level"], entry["problem_id"])
            self.assertNotIn(key, keys, "duplicate family position: %r" % (key,))
            keys.add(key)
            families.add(entry["family"])
        expected = {(1, pid) for pid in range(1, 101)}
        expected |= {(2, pid) for pid in range(1, 101)}
        expected |= {(3, pid) for pid in range(1, 51)}
        self.assertEqual(keys, expected)
        self.assertTrue(families)
        self.assertLessEqual(families, set(ALLOWED_FAMILIES))

    def _table_cells(self, line):
        return [part.strip() for part in line.strip().strip("|").split("|")]

    def test_numeric_report_markdown_tables_are_seven_columns(self):
        root, evidence = self._make_root()
        json_out = os.path.join(root, "numeric_report.json")
        md_out = os.path.join(root, "NUMERIC_ERRORS.md")
        proc = self._run_report(root, evidence, json_out, md_out)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        with open(json_out, encoding="utf-8") as fh:
            report = json.load(fh)
        self.assertEqual(report["schema"], "kb_musa_numeric_report/4.0.0")
        for level in ("1", "2", "3"):
            self.assertEqual(set(report["families"][level]), set(ALLOWED_FAMILIES))
        self.assertEqual(sum(row["records"] for row in report["families"]["1"].values()), 1)
        self.assertEqual(len(report["large_abs_errors"]), 1)
        self.assertEqual(report["large_abs_errors"][0]["family"], "matmul")
        self.assertIn("worst_error", report["large_abs_errors"][0])

        with open(md_out, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        header_at = lines.index("| cell | family | result | max_abs | relative | ref scale | min margin |")
        self.assertEqual(len(self._table_cells(lines[header_at])), 7)
        self.assertEqual(len(self._table_cells(lines[header_at + 1])), 7)
        data_at = header_at + 2
        self.assertTrue(lines[data_at].startswith("| 1-001-"))
        self.assertEqual(len(self._table_cells(lines[data_at])), 7)

        # An empty large-error table must keep the same seven columns.
        with open(os.path.join(evidence, "runs", "1" * 32, "record.json"), encoding="utf-8") as fh:
            record = json.load(fh)
        record["max_abs_diff"] = 0.0
        _write_json(os.path.join(evidence, "runs", "1" * 32, "record.json"), record)
        proc = self._run_report(root, evidence, json_out, md_out)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        with open(md_out, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        header_at = lines.index("| cell | family | result | max_abs | relative | ref scale | min margin |")
        self.assertEqual(len(self._table_cells(lines[header_at + 1])), 7)
        self.assertEqual(lines[header_at + 2], "| - | - | - | - | - | - | - |")
        with open(json_out, encoding="utf-8") as fh:
            self.assertEqual(json.load(fh)["large_abs_errors"], [])

    def test_numeric_report_rejects_bad_families(self):
        base = self._family_entries()
        entries = base["entries"]
        missing = dict(base, entries=entries[:-1])
        duplicate = dict(base, entries=entries + [dict(entries[0])])
        unknown_entries = [dict(e) for e in entries]
        unknown_entries[0]["family"] = "mystery"
        unknown = dict(base, entries=unknown_entries)
        for label, families in (("missing", missing), ("duplicate", duplicate),
                                ("unknown", unknown)):
            with self.subTest(label=label):
                root, evidence = self._make_root(families=families)
                json_out = os.path.join(root, "numeric_report.json")
                md_out = os.path.join(root, "NUMERIC_ERRORS.md")
                proc = self._run_report(root, evidence, json_out, md_out)
                self.assertNotEqual(proc.returncode, 0, label)
                self.assertIn("families", (proc.stderr or "").lower(), label)
                self.assertFalse(os.path.exists(json_out), label)


# ---------------------------------------------------------------------------
# MUSA: shared kernel library (skipped without a device)
# ---------------------------------------------------------------------------
@unittest.skipUnless(HAVE_MUSA, "MUSA device not available (CPU-only window or no torch_musa)")
class TestKernelLibrary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = kb_ops_lib.HEADER + "".join(kb_ops_lib.BLOCKS[name] for name in kb_ops_lib.FUNCTIONS)
        cls.kb = load_inline(name="kb_ops_test_v2", cpp_sources=source,
                             functions=list(kb_ops_lib.FUNCTIONS), verbose=False)
        cls.dev = "musa"
        cls.helper = _load_kernel_helper(cls.kb)
        cls.KBUnary = cls.helper["_KBUnary"]

    def t(self, *shape):
        return torch.randn(*shape, device=self.dev, dtype=torch.float32)

    # -- unary ------------------------------------------------------------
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

    def test_unary_non_contiguous_and_empty(self):
        base = self.t(4, 5, 6)
        view = base.transpose(1, 2)
        ref_close(self, self.kb.kb_unary(view, 0, 0.0, 0.0), F.relu(view))
        empty = torch.empty(0, 3, device=self.dev)
        try:
            out = self.kb.kb_unary(empty, 0, 0.0, 0.0)
        except Exception:  # noqa: BLE001 - zero-grid launch guard is a clean rejection
            pass
        else:
            self.assertEqual(tuple(out.shape), (0, 3))
            self.assertEqual(out.numel(), 0)

    def test_unary_dtype_rejected(self):
        for dtype in (torch.float64, torch.float16, torch.int32, torch.bfloat16):
            with self.assertRaisesRegex(Exception, "float32"):
                self.kb.kb_unary(torch.empty(4, 4, device=self.dev, dtype=dtype), 0, 0.0, 0.0)

    def test_inplace_unary_matches_torch(self):
        x = self.t(4, 7)
        before = x.clone()
        module = self.KBUnary(0, inplace=True)
        out = module(x)
        self.assertIs(out, x, "inplace _KBUnary must return the input object")
        self.assertTrue(torch.equal(x, F.relu(before)))
        y = self.t(4, 7)
        y_before = y.clone()
        out2 = self.KBUnary(0, inplace=False)(y)
        self.assertIsNot(out2, y)
        self.assertTrue(torch.equal(y, y_before))
        self.assertTrue(torch.allclose(out2, F.relu(y_before), atol=ATOL, rtol=RTOL))

    # -- scale ------------------------------------------------------------
    def test_scale(self):
        x = self.t(3, 5)
        ref_close(self, self.kb.kb_scale(x, 2.5, 0.0), x * 2.5)

    # -- binary -----------------------------------------------------------
    def test_binary_broadcast_cases(self):
        a = self.t(4, 1, 3, 1)
        b = self.t(1, 5, 1, 2)
        for op, fn in [(0, torch.add), (1, torch.sub), (2, torch.mul), (3, torch.div),
                       (4, torch.minimum), (5, torch.maximum)]:
            ref_close(self, self.kb.kb_binary(a, b, op), fn(a, b))
        s = self.t(1)
        ref_close(self, self.kb.kb_binary(a, s, 0), a + s)
        ref_close(self, self.kb.kb_binary(s, a, 0), s + a)

    def test_binary_zero_dim_scalars(self):
        a = torch.tensor(2.5, device=self.dev)
        b = torch.tensor(3.5, device=self.dev)
        out = self.kb.kb_binary(a, b, 0)
        self.assertEqual(tuple(out.shape), ())
        self.assertAlmostEqual(out.item(), 6.0, places=5)
        m = self.t(2, 3)
        ref_close(self, self.kb.kb_binary(a, m, 2), a * m)

    def test_binary_empty_tensor(self):
        a = torch.empty(0, 3, device=self.dev)
        b = self.t(1, 3)
        try:
            out = self.kb.kb_binary(a, b, 0)
        except Exception:  # noqa: BLE001 - zero-grid launch guard is a clean rejection
            pass
        else:
            self.assertEqual(tuple(out.shape), (0, 3))
            self.assertEqual(out.numel(), 0)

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
        with self.assertRaisesRegex(Exception, "negative strides"):
            self.kb.kb_binary(x, y, 0)

    def test_binary_incompatible_shapes_rejected(self):
        with self.assertRaises(Exception):
            self.kb.kb_binary(self.t(3, 4), self.t(5, 6), 0)

    def test_binary_op_rejected(self):
        with self.assertRaisesRegex(Exception, "invalid op"):
            self.kb.kb_binary(self.t(2, 2), self.t(2, 2), 9)

    def test_binary_dtypes_rejected(self):
        for dtype in (torch.float64, torch.float16, torch.int32, torch.bfloat16):
            with self.assertRaisesRegex(Exception, "float32"):
                self.kb.kb_binary(torch.empty(2, 2, device=self.dev, dtype=dtype),
                                  self.t(2, 2), 0)

    def test_exception_propagates_and_stream_is_usable_afterwards(self):
        with self.assertRaisesRegex(Exception, "float32"):
            self.kb.kb_binary(torch.empty(2, 2, device=self.dev, dtype=torch.float64),
                              self.t(2, 2), 0)
        a, b = self.t(2, 2), self.t(2, 2)
        ref_close(self, self.kb.kb_binary(a, b, 1), a - b)

    # -- reduce -----------------------------------------------------------
    def test_reduce_ops(self):
        x = self.t(3, 4, 5)
        for op, fn in [(0, torch.sum), (1, torch.mean), (2, torch.amin), (3, torch.amax), (4, torch.mean)]:
            got = self.kb.kb_reduce(x, [1], False, op)
            ref_close(self, got, fn(x, dim=1))
            got_keep = self.kb.kb_reduce(x, [1], True, op)
            ref_close(self, got_keep, fn(x, dim=1, keepdim=True))
        ref_close(self, self.kb.kb_reduce(x, [0, 1], False, 0), x.reshape(3 * 4, 5).sum(0))

    def test_reduce_negative_dims_and_keepdim(self):
        x = self.t(3, 4, 5)
        for dim in (-1, -2, -3):
            for keep in (False, True):
                got = self.kb.kb_reduce(x, [dim], keep, 0)
                expected = torch.sum(x, dim=dim, keepdim=keep)
                ref_close(self, got, expected)
        # A negative dim may also contribute to a contiguous block.
        ref_close(self, self.kb.kb_reduce(x, [-2, -1], False, 1), torch.mean(x, dim=(1, 2)))

    def test_reduce_empty_non_reduced_dim(self):
        x = torch.empty(2, 0, 3, device=self.dev)
        expected = torch.sum(x, dim=0)
        try:
            got = self.kb.kb_reduce(x, [0], False, 0)
        except Exception:  # noqa: BLE001 - zero-grid launch guard is a clean rejection
            pass
        else:
            self.assertEqual(tuple(got.shape), tuple(expected.shape))
            self.assertEqual(got.numel(), 0)

    def test_reduce_non_contiguous(self):
        base = self.t(3, 5, 4)
        view = base.transpose(1, 2)
        ref_close(self, self.kb.kb_reduce(view, [-1], False, 0), torch.sum(view, dim=-1))
        ref_close(self, self.kb.kb_reduce(view, [0], False, 1), torch.mean(view, dim=0))

    def test_reduce_rejections(self):
        x = self.t(3, 4, 5)
        for dims in ([0, 2], [1, 1], [3], [-4]):
            with self.assertRaises(Exception):
                self.kb.kb_reduce(x, dims, False, 0)
        empty = torch.randn(2, 0, 3, device=self.dev)
        with self.assertRaisesRegex(Exception, "empty dimension"):
            self.kb.kb_reduce(empty, [1], False, 0)
        with self.assertRaisesRegex(Exception, "invalid op"):
            self.kb.kb_reduce(x, [1], False, 9)

    def test_reduce_dtypes_rejected(self):
        for dtype in (torch.float64, torch.float16, torch.int32, torch.bfloat16):
            with self.assertRaisesRegex(Exception, "float32"):
                self.kb.kb_reduce(torch.empty(2, 3, device=self.dev, dtype=dtype), [1], False, 0)

    # -- softmax / logsumexp ---------------------------------------------
    def test_softmax(self):
        x = self.t(3, 4, 5)
        for dim in (0, 1, 2, -1, -2, -3):
            ref_close(self, self.kb.kb_softmax(x, dim), F.softmax(x, dim=dim))
        with self.assertRaisesRegex(Exception, "bad softmax dim"):
            self.kb.kb_softmax(x, 3)
        with self.assertRaisesRegex(Exception, "bad softmax dim"):
            self.kb.kb_softmax(x, -4)

    def test_softmax_non_contiguous_and_empty_dim(self):
        base = self.t(3, 5, 4)
        view = base.transpose(1, 2)
        ref_close(self, self.kb.kb_softmax(view, -1), F.softmax(view, dim=-1))
        empty = torch.empty(2, 0, 3, device=self.dev)
        try:
            out = self.kb.kb_softmax(empty, 1)
        except Exception:  # noqa: BLE001 - a clean rejection is acceptable for the empty case
            pass
        else:
            self.assertEqual(tuple(out.shape), (2, 0, 3))
            self.assertEqual(out.numel(), 0)

    def test_softmax_dtype_rejected(self):
        with self.assertRaisesRegex(Exception, "float32"):
            self.kb.kb_softmax(torch.empty(2, 3, device=self.dev, dtype=torch.float64), -1)

    def test_logsumexp_dim_boundaries_and_recovery(self):
        x = self.t(3, 4, 5)
        for dim in (2, -1, -3):
            for keep in (False, True):
                got = self.kb.kb_logsumexp(x, dim, keep)
                ref_close(self, got.cpu(), torch.logsumexp(x.cpu(), dim=dim, keepdim=keep))
        for dim in (3, -4):
            with self.assertRaisesRegex(Exception, "dim out of range"):
                self.kb.kb_logsumexp(x, dim, False)
        # a rejected call must not poison the following valid launch
        ref_close(self, self.kb.kb_logsumexp(x, -1, False), torch.logsumexp(x, dim=-1))

    def test_logsumexp_zero_dim(self):
        x = torch.tensor(2.5, device=self.dev)
        for dim in (0, -1):
            for keep in (False, True):
                got = self.kb.kb_logsumexp(x, dim, keep)
                ref_close(self, got.cpu(), torch.logsumexp(x.cpu(), dim=dim, keepdim=keep))
                self.assertEqual(tuple(got.shape), ())
        for dim in (1, -2):
            with self.assertRaisesRegex(Exception, "dim out of range"):
                self.kb.kb_logsumexp(x, dim, False)

    def test_logsumexp_empty_reduction_dim(self):
        x = torch.empty(2, 0, 3, device=self.dev)
        for keep in (False, True):
            got = self.kb.kb_logsumexp(x, 1, keep)
            ref_close(self, got.cpu(), torch.logsumexp(x.cpu(), dim=1, keepdim=keep))
            self.assertTrue(torch.isneginf(got.cpu()).all())

    def test_logsumexp_non_contiguous(self):
        base = self.t(3, 5, 4)
        view = base.transpose(1, 2)
        ref_close(self, self.kb.kb_logsumexp(view, -1, False), torch.logsumexp(view, dim=-1))

    def test_logsumexp_dtype_rejected(self):
        with self.assertRaisesRegex(Exception, "float32"):
            self.kb.kb_logsumexp(torch.empty(2, 3, device=self.dev, dtype=torch.float64), -1, False)

    # -- MHA kernel path --------------------------------------------------
    def test_slow_mha_kernel_softmax_parity(self):
        Slow = _load_slow_mha("_KB.kb_softmax(scores, -1)", kb=self.kb)
        mha = nn.MultiheadAttention(8, 2, batch_first=True, dropout=0.0).to(self.dev)
        mha.eval()
        x = torch.randn(2, 5, 8, device=self.dev)
        # MUSA does not implement aten::_native_multi_head_attention; use the same
        # module state on CPU as the reference instead of the unsupported fast path.
        cpu = nn.MultiheadAttention(8, 2, batch_first=True, dropout=0.0).eval()
        cpu.load_state_dict(mha.state_dict())
        with torch.no_grad():
            ref_out, ref_w = cpu(x.cpu(), x.cpu(), x.cpu(),
                                 need_weights=True, average_attn_weights=True)
            out, weights = Slow(mha).eval()(x, need_weights=True, average_attn_weights=True)
        self.assertTrue(torch.allclose(out.cpu(), ref_out, atol=ATOL, rtol=RTOL))
        self.assertTrue(torch.allclose(weights.cpu(), ref_w, atol=ATOL, rtol=RTOL))

    # -- broadcast memory evidence ---------------------------------------
    def test_broadcast_memory(self):
        """A broadcast binary op must not materialize either expanded input."""
        channels, side = 64, 256
        a = torch.randn(1, channels, 1, 1, 1, device=self.dev)
        b = torch.randn(1, 1, 1, side, side, device=self.dev)
        expected = a + b
        out_shape = [1, channels, 1, side, side]
        out_bytes = out_shape[0] * out_shape[1] * out_shape[2] * out_shape[3] * out_shape[4] * 4
        self.assertEqual(out_bytes, 16777216)
        tolerance = 1.8
        warmup, repeats = 3, 5

        torch.musa.synchronize()
        for _ in range(warmup):
            warm = self.kb.kb_binary(a, b, 0)
            del warm
        torch.musa.synchronize()

        records = []
        for iteration in range(repeats):
            torch.musa.synchronize()
            torch.musa.empty_cache()
            torch.musa.reset_peak_memory_stats()
            before = torch.musa.memory_allocated()
            out = self.kb.kb_binary(a, b, 0)
            torch.musa.synchronize()
            peak = torch.musa.max_memory_allocated()
            growth = peak - before
            max_abs = (out - expected).abs().max().item()
            self.assertEqual(tuple(out.shape), tuple(out_shape))
            self.assertLessEqual(max_abs, 1e-5)
            records.append({"iteration": iteration, "before_bytes": before,
                            "peak_bytes": peak, "growth_bytes": growth,
                            "max_abs_diff": max_abs})
            del out
        worst = max(records, key=lambda r: r["growth_bytes"])
        self.assertLessEqual(worst["growth_bytes"], out_bytes * tolerance,
                             f"broadcast allocated {worst['growth_bytes']} bytes "
                             f"for a {out_bytes}-byte output")
        print("kernel_memory_raw_log:", json.dumps(records))

        def env_or_none(*names):
            for name in names:
                value = os.environ.get(name)
                if value:
                    return value
            return None

        device_name = torch.musa.get_device_name(0)
        run_id = f"r305-mem-{uuid.uuid4().hex[:12]}"
        payload = {
            "schema": "kb_kernel_memory/1.0.0",
            "test": "tests.test_kb_ops_musa.TestKernelLibrary.test_broadcast_memory",
            "status": "measured",
            "run_id": run_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "device": {
                "name": device_name,
                "device_instance_id": env_or_none("KB_DEVICE_INSTANCE_ID", "DSH_DEVICE_INSTANCE_ID"),
                "snapshot_id": env_or_none("KB_SNAPSHOT_ID", "DSH_SNAPSHOT_ID"),
            },
            "inputs": {
                "a": {"shape": [1, channels, 1, 1, 1], "dtype": "float32"},
                "b": {"shape": [1, 1, 1, side, side], "dtype": "float32"},
            },
            "output": {"shape": out_shape, "dtype": "float32"},
            "theoretical_bytes": out_bytes,
            "theoretical_bytes_formula": "1*64*1*256*256*4",
            "tolerance_ratio": tolerance,
            "protocol": {
                "warmup_iterations": warmup,
                "measured_iterations": repeats,
                "sync": "torch.musa.synchronize() before and after every measured iteration",
                "measurement": ("delta of torch.musa.max_memory_allocated() over "
                                "torch.musa.memory_allocated() after torch.musa.empty_cache() "
                                "and torch.musa.reset_peak_memory_stats()"),
            },
            "measurement": {
                "out_bytes": out_bytes,
                "peak_growth_bytes": worst["growth_bytes"],
                "ratio": worst["growth_bytes"] / out_bytes,
                "tolerance_ratio": tolerance,
                "records": records,
            },
            "raw_log": records,
            "tool_sha256": {
                "tools/kb_ops_lib.py": _sha256_file(os.path.join(ROOT, "tools", "kb_ops_lib.py")),
                "tools/gen_l3.py": _sha256_file(GEN_L3),
                "tools/gen_l2_ops.py": _sha256_file(GEN_L2),
                "tests/test_kb_ops_musa.py": _sha256_file(os.path.abspath(__file__)),
            },
            "code_sha": {"git_head": _git_head()},
            "environment": {
                "python_version": platform.python_version(),
                "torch_version": torch.__version__,
                "torch_musa_version": getattr(getattr(torch, "version", None), "musa", None),
                "platform": platform.platform(),
                "device_count": int(torch.musa.device_count())
                if hasattr(torch.musa, "device_count") else None,
            },
        }
        path = MEMORY_JSON
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + f".tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, indent=1)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)


if __name__ == "__main__":
    unittest.main()
