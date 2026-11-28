#!/usr/bin/env python3
"""Generate L3 MUSA products.

variant="kernel"  : full-model port + activation/BatchNorm module kernels + inline
                    F.relu/F.gelu/F.silu/F.softmax rewritten to MUSA kernels +
                    Python multi-head attention using kb_softmax.
variant="library" : full-model library-dispatch baseline (no custom kernels).
Both variants bypass torch fused fast paths without MUSA kernels
(aten::_transformer_encoder_layer_fwd / _native_multi_head_attention).
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kb_ops_lib import HEADER as KB_HEADER, BLOCKS as KB_BLOCKS  # noqa: E402

UNARY = {"relu": 0, "sigmoid": 1, "tanh": 2, "gelu": 3, "mish": 4, "hardswish": 5,
         "silu": 6, "swish": 6, "softplus": 9, "exp": 10}
PATCH = ("nn.ReLU", "nn.ReLU6", "nn.GELU", "nn.Tanh", "nn.Sigmoid", "nn.LeakyReLU",
         "nn.Hardswish", "nn.SiLU")

SLOW_MHA_TMPL = r'''
class _SlowMHA(nn.Module):
    """Python multi-head self-attention (same math as nn.MultiheadAttention slow path)."""
    def __init__(self, mha):
        super().__init__()
        self.embed_dim = mha.embed_dim
        self.num_heads = mha.num_heads
        self.dropout = mha.dropout
        self.batch_first = mha.batch_first
        self.in_proj_weight = mha.in_proj_weight
        self.in_proj_bias = mha.in_proj_bias
        self.out_proj = mha.out_proj
        self._qkv_same_embed_dim = getattr(mha, "_qkv_same_embed_dim", True)
        self.bias_k = getattr(mha, "bias_k", None)
        self.bias_v = getattr(mha, "bias_v", None)
        self.add_zero_attn = getattr(mha, "add_zero_attn", False)

    def forward(self, query, key=None, value=None, key_padding_mask=None, need_weights=False,
                attn_mask=None, average_attn_weights=True, is_causal=False):
        # Only self-attention is implemented.  Everything that would silently need a
        # different math path is rejected explicitly instead of being approximated.
        if (key is not None and key is not query) or (value is not None and value is not query):
            raise NotImplementedError("_SlowMHA: cross-attention is not supported")
        if is_causal:
            raise NotImplementedError("_SlowMHA: is_causal is not supported")
        if self.bias_k is not None or self.bias_v is not None:
            raise NotImplementedError("_SlowMHA: bias_k/bias_v are not supported")
        if self.add_zero_attn:
            raise NotImplementedError("_SlowMHA: add_zero_attn is not supported")
        if not self._qkv_same_embed_dim:
            raise NotImplementedError("_SlowMHA: kdim/vdim different from embed_dim is not supported")
        bf = self.batch_first
        if not bf:
            query = query.transpose(0, 1)
        if key is None:
            key = query
        if value is None:
            value = query
        if not bf:
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)
        b, t, c = query.shape
        qkv = torch.nn.functional.linear(query, self.in_proj_weight, self.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        h = self.num_heads
        d = c // h
        q = q.view(b, t, h, d).transpose(1, 2)
        k = k.view(b, t, h, d).transpose(1, 2)
        v = v.view(b, t, h, d).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (d ** 0.5)
        if attn_mask is not None:
            if attn_mask.dim() == 3:
                raise NotImplementedError("_SlowMHA: 3D attn_mask is not supported")
            if attn_mask.dtype == torch.bool:
                scores = scores.masked_fill(attn_mask, float("-inf"))
            else:
                scores = scores + attn_mask
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
        attn = __SOFTMAX__
        if self.dropout:
            attn = torch.nn.functional.dropout(attn, p=self.dropout, training=self.training)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(b, t, c)
        out = self.out_proj(out)
        if not bf:
            out = out.transpose(0, 1)
        if need_weights:
            weights = attn.mean(dim=1) if average_attn_weights else attn
            return out, weights
        return out, None
'''

TRANSFORMER_PATCH = r'''
def _kb_disable_transformer_fastpath(mod):
    for name, child in list(mod.named_children()):
        if isinstance(child, nn.TransformerEncoderLayer):
            child.activation_relu_or_gelu = 0
            _kb_disable_transformer_fastpath(child)
        elif isinstance(child, nn.MultiheadAttention):
            setattr(mod, name, _SlowMHA(child))
        else:
            _kb_disable_transformer_fastpath(child)
'''

KERNEL_HELPER = r'''
class _KBUnary(nn.Module):
    """MUSA unary activation; inplace=True keeps torch's alias + mutation semantics."""

    def __init__(self, op, p0=0.0, p1=0.0, inplace=False):
        super().__init__()
        self.op = op
        self.p0 = p0
        self.p1 = p1
        self.inplace = bool(inplace)

    def forward(self, x):
        out = _KB.kb_unary(x, self.op, self.p0, self.p1)
        if not self.inplace:
            return out
        # nn.ReLU(inplace=True) returns its input object and mutates it in place;
        # reproduce both properties even though kb_unary allocates a fresh output.
        x.copy_(out)
        return x


def _kb_unary_inplace(x, op, p0=0.0, p1=0.0):
    out = _KB.kb_unary(x, op, p0, p1)
    x.copy_(out)
    return x


class _KBBatchNorm(nn.Module):
    def __init__(self, bn):
        super().__init__()
        self.weight = bn.weight
        self.bias = bn.bias
        self.register_buffer("running_mean", bn.running_mean)
        self.register_buffer("running_var", bn.running_var)
        self.eps = bn.eps

    def forward(self, x):
        return _KB.kb_batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias, self.eps)


def _kb_patch(mod):
    for name, child in list(mod.named_children()):
        if isinstance(child, nn.ReLU):
            setattr(mod, name, _KBUnary(0, inplace=getattr(child, "inplace", False)))
        elif isinstance(child, nn.ReLU6):
            setattr(mod, name, _KBUnary(7, 0.0, 6.0, inplace=getattr(child, "inplace", False)))
        elif isinstance(child, nn.GELU):
            # kb_unary op 3 is the exact erf GELU.  The tanh approximation is a
            # different function, so keep the torch module instead of changing it.
            if getattr(child, "approximate", "none") == "none":
                setattr(mod, name, _KBUnary(3))
        elif isinstance(child, nn.Tanh):
            setattr(mod, name, _KBUnary(2))
        elif isinstance(child, nn.Sigmoid):
            setattr(mod, name, _KBUnary(1))
        elif isinstance(child, nn.LeakyReLU):
            setattr(mod, name, _KBUnary(8, float(child.negative_slope), 0.0,
                                        inplace=getattr(child, "inplace", False)))
        elif isinstance(child, nn.Hardswish):
            setattr(mod, name, _KBUnary(5, inplace=getattr(child, "inplace", False)))
        elif isinstance(child, nn.SiLU):
            setattr(mod, name, _KBUnary(6, inplace=getattr(child, "inplace", False)))
        elif isinstance(child, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)) and child.affine:
            setattr(mod, name, _KBBatchNorm(child))
        else:
            _kb_patch(child)
'''


def rename(src: str) -> str | None:
    if "class Model(nn.Module)" not in src:
        return None
    s = re.sub(r"^class Model\(nn\.Module\):", "class ModelNew(nn.Module):", src, count=1, flags=re.M)
    return re.sub(r"super\(\s*Model\s*,", "super(ModelNew,", s)


def _is_func(node, names):
    if not isinstance(node, ast.Attribute):
        return None
    root = node.value
    ok = False
    if isinstance(root, ast.Name) and root.id == "F":
        ok = True
    elif isinstance(root, ast.Attribute):
        if isinstance(root.value, ast.Attribute) and isinstance(root.value.value, ast.Name) \
                and root.value.value.id == "torch" and root.value.attr == "nn" and root.attr == "functional":
            ok = True
        elif isinstance(root.value, ast.Name) and root.value.id == "torch":
            ok = True
    if ok and node.attr in names:
        return node.attr
    return None


def _dim_of(call):
    if len(call.args) > 1 and isinstance(call.args[1], ast.Constant) and isinstance(call.args[1].value, int):
        return str(call.args[1].value)
    for kw in call.keywords:
        if kw.arg == "dim" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, int):
            return str(kw.value.value)
    return "-1"


def rewrite_calls(src: str) -> tuple[str, set[str]]:
    """Rewrite inline F.relu/F.gelu/F.silu/F.softmax/torch.softmax calls to kernels."""
    tree = ast.parse(src)
    edits = []
    used = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _is_func(node.func, set(UNARY) | {"softmax"})
        if name is None:
            continue
        if not node.args:
            continue
        arg = ast.get_source_segment(src, node.args[0])
        if arg is None:
            continue
        if name == "gelu":
            approx = next((kw.value for kw in node.keywords if kw.arg == "approximate"), None)
            if approx is None and len(node.args) > 1:
                approx = node.args[1]  # F.gelu(x, "tanh") positional form
            if approx is not None and not (isinstance(approx, ast.Constant) and approx.value in ("none", None)):
                continue  # tanh approximation / dynamic flag: keep the torch call
        inplace = next((kw.value for kw in node.keywords if kw.arg == "inplace"), None)
        if inplace is not None and not (isinstance(inplace, ast.Constant) and inplace.value is False):
            if not (isinstance(inplace, ast.Constant) and inplace.value is True):
                continue  # dynamic inplace flag: keep the torch call
            if name == "softmax" or not isinstance(node.args[0], (ast.Name, ast.Attribute)):
                continue  # cannot alias an rvalue; keep the torch call
            repl = f"_kb_unary_inplace({arg}, {UNARY[name]}, 0.0, 0.0)"
            used.add("kb_unary")
            edits.append((node.lineno, node.col_offset, node.end_lineno, node.end_col_offset, repl))
            continue
        if name == "softmax":
            if any(kw.arg == "dtype" for kw in node.keywords):
                continue
            repl = f"_KB.kb_softmax({arg}, {_dim_of(node)})"
            used.add("kb_softmax")
        else:
            if any(kw.arg == "dtype" for kw in node.keywords):
                continue
            repl = f"_KB.kb_unary({arg}, {UNARY[name]}, 0.0, 0.0)"
            used.add("kb_unary")
        edits.append((node.lineno, node.col_offset, node.end_lineno, node.end_col_offset, repl))
    lines = src.splitlines(keepends=True)
    # keep outermost edits only (nested calls are replaced by their parent rewrite)
    edits.sort(key=lambda e: (e[0], e[1], -(e[2]), -(e[3])))
    kept, last = [], None
    for e in edits:
        start, end = (e[0], e[1]), (e[2], e[3])
        if last is not None and start < last:
            continue
        kept.append(e)
        last = end
    for (sl, sc, el, ec, repl) in sorted(kept, reverse=True):
        start = sum(len(x) for x in lines[: sl - 1]) + sc
        end = sum(len(x) for x in lines[: el - 1]) + ec
        src = src[:start] + repl + src[end:]
    return src, used


def build(src: str, pid: int, variant: str) -> str | None:
    s = rename(src)
    if s is None:
        return None
    needs_mha = ("MultiheadAttention" in s) or ("TransformerEncoder" in s)
    if variant == "kernel":
        s, used = rewrite_calls(s)
    else:
        used = set()
    tree = ast.parse(s)
    cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ModelNew"), None)
    if cls is None:
        return None
    init = next((n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
    if init is None:
        return None
    blocks = set(used)
    if variant == "kernel":
        blocks |= {"kb_unary", "kb_batch_norm"}
        if needs_mha:
            blocks.add("kb_softmax")
    lines = s.splitlines()
    insert = ["        _kb_disable_transformer_fastpath(self)"]
    if variant == "kernel":
        insert.insert(0, "        _kb_patch(self)")
    for line in reversed(insert):
        lines.insert(init.end_lineno, line)
    body = "\n".join(lines)
    mha_src = SLOW_MHA_TMPL.replace("__SOFTMAX__",
                                    "_KB.kb_softmax(scores, -1)" if variant == "kernel" else "torch.softmax(scores, dim=-1)")
    mha = mha_src if needs_mha else ""
    if variant == "kernel":
        blocks = sorted(blocks)
        ext_src = KB_HEADER + "".join(KB_BLOCKS[n] for n in blocks)
        header = (
            "import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n"
            "from kernelbench.musa_extension import load_inline\n\n"
            f'_KB_SRC = r"""{ext_src}"""\n\n'
            f'_KB = load_inline(\n    name="kb_l3_p{pid:03d}",\n    cpp_sources=_KB_SRC,\n'
            f"    functions={blocks!r},\n    verbose=False,\n)\n"
            + KERNEL_HELPER
            + mha
            + TRANSFORMER_PATCH
            + "\n\n"
        )
    else:
        header = "import torch\nimport torch.nn as nn\n" + mha + TRANSFORMER_PATCH + "\n\n"
    return header + body + "\n"


def _fail(message, code=2):
    print(f"gen_l3: error: {message}", file=sys.stderr)
    return code


def _write_atomic(path, text):
    """Write text next to path and atomically replace it; never leaves a partial file."""
    directory = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(prefix=".gen_l3-", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _parse_ids(raw):
    return [int(x) for x in raw.split(",") if x.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Generate L3 MUSA candidates from a KernelBench level3 corpus.")
    ap.add_argument("--level3-dir", required=True, help="directory with the upstream level3 <id>_<name>.py sources")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--variant", default="kernel", choices=["kernel", "library"])
    ap.add_argument("--ids", default="all")
    args = ap.parse_args(argv)

    src_dir = os.path.abspath(args.level3_dir)
    if not os.path.isdir(src_dir):
        return _fail(f"--level3-dir is not a directory: {src_dir}")
    by_pid = {}
    for f in sorted(os.listdir(src_dir)):
        if not f.endswith(".py"):
            continue
        try:
            pid = int(f.split("_")[0])
        except ValueError:
            return _fail(f"cannot parse a numeric problem id from {f!r}")
        by_pid.setdefault(pid, f)
    if not by_pid:
        return _fail(f"no *.py sources in --level3-dir: {src_dir}")
    if args.ids == "all":
        ids = sorted(by_pid)
    else:
        try:
            ids = _parse_ids(args.ids)
        except ValueError:
            return _fail(f"--ids must be 'all' or comma-separated ints, got {args.ids!r}")
        if not ids:
            return _fail("--ids is empty")
        unknown = [pid for pid in ids if pid not in by_pid]
        if unknown:
            return _fail(f"--ids not present in --level3-dir: {unknown}")

    out_root = os.path.abspath(args.out_root)
    if os.path.exists(out_root) and not os.path.isdir(out_root):
        return _fail(f"--out-root is not a directory: {out_root}")
    try:
        os.makedirs(out_root, exist_ok=True)
        probe = tempfile.NamedTemporaryFile(prefix=".gen_l3-probe-", dir=out_root, delete=True)
        probe.close()
    except OSError as exc:
        return _fail(f"--out-root is not writable: {out_root}: {exc}")

    outputs, report, failures = [], [], []
    for pid in ids:
        f = by_pid[pid]
        try:
            with open(os.path.join(src_dir, f), encoding="utf-8") as fh:
                src = fh.read()
            out = build(src, pid, args.variant)
        except Exception as exc:  # noqa: BLE001 - report every source, do not write a partial tree
            failures.append({"pid": pid, "status": "failed", "reason": f"{type(exc).__name__}: {exc}"})
            continue
        if out is None:
            failures.append({"pid": pid, "status": "failed", "reason": "no Model/__init__ in source"})
            continue
        outputs.append((pid, out))
        report.append({"pid": pid, "status": "ok", "bytes": len(out)})

    if failures:
        print(json.dumps({"count": len(ids), "ok": len(outputs), "failed": failures},
                         ensure_ascii=False), file=sys.stderr)
        return _fail("generation failed; no output files were written", 1)

    try:
        for pid, out in outputs:
            d = os.path.join(out_root, f"problem_{pid:03d}")
            os.makedirs(d, exist_ok=True)
            _write_atomic(os.path.join(d, "model_new.py"), out)
        _write_atomic(os.path.join(out_root, "gen_report.json"),
                      json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    except OSError as exc:
        return _fail(f"writing output failed: {exc}", 1)

    print(json.dumps({"count": len(ids), "ok": len(outputs), "failed": []}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
