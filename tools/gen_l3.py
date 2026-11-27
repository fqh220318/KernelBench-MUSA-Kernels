#!/usr/bin/env python3
"""Generate L3 MUSA products.

variant="kernel"  : full-model port; activation + BatchNorm modules replaced by MUSA kernels.
variant="library": full-model library-dispatch baseline (no custom kernels).
Both variants bypass torch fused fast paths that have no MUSA kernel
(aten::_transformer_encoder_layer_fwd / _native_multi_head_attention) by using a
Python multi-head attention with identical math and disabled encoder-layer fast path.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kb_ops_lib import HEADER as KB_HEADER, BLOCKS as KB_BLOCKS  # noqa: E402

USED = ["kb_unary", "kb_batch_norm"]
KERNEL_SRC = KB_HEADER + "".join(KB_BLOCKS[n] for n in USED)

SLOW_MHA = r'''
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

    def forward(self, query, key=None, value=None, key_padding_mask=None, need_weights=False,
                attn_mask=None, average_attn_weights=True, is_causal=False):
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
            if attn_mask.dtype == torch.bool:
                scores = scores.masked_fill(attn_mask, float("-inf"))
            else:
                scores = scores + attn_mask
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        if self.dropout:
            attn = torch.nn.functional.dropout(attn, p=self.dropout, training=self.training)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(b, t, c)
        out = self.out_proj(out)
        if not bf:
            out = out.transpose(0, 1)
        return out, None
'''

TRANSFORMER_PATCH = r'''
def _kb_disable_transformer_fastpath(mod):
    for name, child in list(mod.named_children()):
        if isinstance(child, nn.TransformerEncoderLayer):
            # only used by the fused fast path; the reference slow path uses self.activation
            child.activation_relu_or_gelu = 0
            _kb_disable_transformer_fastpath(child)
        elif isinstance(child, nn.MultiheadAttention):
            setattr(mod, name, _SlowMHA(child))
        else:
            _kb_disable_transformer_fastpath(child)
'''

KERNEL_HELPER = r'''
class _KBUnary(nn.Module):
    def __init__(self, op, p0=0.0, p1=0.0):
        super().__init__()
        self.op = op
        self.p0 = p0
        self.p1 = p1

    def forward(self, x):
        return _KB.kb_unary(x, self.op, self.p0, self.p1)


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
            setattr(mod, name, _KBUnary(0))
        elif isinstance(child, nn.ReLU6):
            setattr(mod, name, _KBUnary(7, 0.0, 6.0))
        elif isinstance(child, nn.GELU):
            setattr(mod, name, _KBUnary(3))
        elif isinstance(child, nn.Tanh):
            setattr(mod, name, _KBUnary(2))
        elif isinstance(child, nn.Sigmoid):
            setattr(mod, name, _KBUnary(1))
        elif isinstance(child, nn.LeakyReLU):
            setattr(mod, name, _KBUnary(8, float(child.negative_slope)))
        elif isinstance(child, nn.Hardswish):
            setattr(mod, name, _KBUnary(5))
        elif isinstance(child, nn.SiLU):
            setattr(mod, name, _KBUnary(6))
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


def build(src: str, pid: int, variant: str) -> str | None:
    s = rename(src)
    if s is None:
        return None
    tree = ast.parse(s)
    cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ModelNew"), None)
    if cls is None:
        return None
    init = next((n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
    if init is None:
        return None
    lines = s.splitlines()
    insert = ["        _kb_disable_transformer_fastpath(self)"]
    if variant == "kernel":
        insert.insert(0, "        _kb_patch(self)")
    for line in reversed(insert):
        lines.insert(init.end_lineno, line)
    body = "\n".join(lines)
    if variant == "kernel":
        header = (
            "import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n"
            "from kernelbench.musa_extension import load_inline\n\n"
            f'_KB_SRC = r"""{KERNEL_SRC}"""\n\n'
            f'_KB = load_inline(\n    name="kb_l3_p{pid:03d}",\n    cpp_sources=_KB_SRC,\n'
            f"    functions={USED!r},\n    verbose=False,\n)\n"
            + KERNEL_HELPER
            + SLOW_MHA
            + TRANSFORMER_PATCH
            + "\n\n"
        )
    else:
        header = "import torch\nimport torch.nn as nn\n" + SLOW_MHA + TRANSFORMER_PATCH + "\n\n"
    return header + body + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level3-dir", default="/root/MUSA_Operator_Compliance/KernelBench/level3")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--variant", default="kernel", choices=["kernel", "library"])
    ap.add_argument("--ids", default="all")
    args = ap.parse_args()
    report = []
    for f in sorted(os.listdir(args.level3_dir)):
        if not f.endswith(".py"):
            continue
        pid = int(f.split("_")[0])
        if args.ids != "all" and pid not in [int(x) for x in args.ids.split(",")]:
            continue
        src = open(os.path.join(args.level3_dir, f), encoding="utf-8").read()
        out = build(src, pid, args.variant)
        if out is None:
            report.append({"pid": pid, "status": "failed"})
            continue
        d = os.path.join(args.out_root, f"problem_{pid:03d}")
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, "model_new.py"), "w", encoding="utf-8").write(out)
        report.append({"pid": pid, "status": "ok", "bytes": len(out)})
    json.dump(report, open(os.path.join(args.out_root, "gen_report.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({"count": len(report), "ok": sum(1 for r in report if r["status"] == "ok"),
                      "failed": [r["pid"] for r in report if r["status"] != "ok"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
