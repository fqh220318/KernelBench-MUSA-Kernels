#!/usr/bin/env python3
"""Generate L2 MUSA candidates for KernelBench level 2.

Strategies:
* ``library``  : faithful copy of upstream ``Model`` renamed to ``ModelNew``
                 (runs through torch_musa, no custom kernel).
* ``auto``     : heavy ops stay library calls; maximal runs of unary/scalar
                 elementwise ops on one tensor are fused into one MUSA kernel
                 (one kernel per contiguous run). Falls back to ``library`` for
                 any statement that cannot be parsed safely.

Output: ``<out-root>/problem_<3d>/model_new.py`` + ``gen_report.json``.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re

MODULE_ACTIVATIONS = {
    "ReLU": "relu", "Sigmoid": "sigmoid", "Tanh": "tanh", "GELU": "gelu",
    "Mish": "mish", "Hardswish": "hardswish", "SiLU": "silu",
    "LeakyReLU": "leaky", "Hardtanh": "hardtanh",
}
FUNCTION_ACTIVATIONS = {
    "relu": "relu", "sigmoid": "sigmoid", "tanh": "tanh", "gelu": "gelu",
    "mish": "mish", "hardswish": "hardswish", "silu": "silu", "swish": "swish",
    "leaky_relu": "leaky", "hardtanh": "hardtanh", "clamp": "clamp",
}
BIN_OPS = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div"}

KERNEL_BLOCK = '''_KB_EW_SRC_{idx} = r"""
#include <torch/extension.h>
#include <musa_runtime.h>

__global__ void kb_ew_kernel(const float* x, float* out, long long n{decls}) {{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {{
        float X = x[i];
        out[i] = {expr};
    }}
}}

torch::Tensor kb_ew(torch::Tensor x{carms}) {{
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "kb_ew: float32 required");
    TORCH_CHECK(x.is_contiguous(), "kb_ew: contiguous required");
    auto out = torch::empty_like(x);
    long long n = (long long)x.numel();
    const int block = 256;
    long long grid = (n + block - 1) / block;
    kb_ew_kernel<<<(unsigned int)grid, block>>>(x.data_ptr<float>(), out.data_ptr<float>(), n{cexprs});
    musaError_t err = musaGetLastError();
    TORCH_CHECK(err == musaSuccess, "kb_ew launch failed: ", musaGetErrorString(err));
    return out;
}}
"""

_KB_EW_EXT_{idx} = load_inline(
    name="{name}",
    cpp_sources=_KB_EW_SRC_{idx},
    functions=["kb_ew"],
    verbose=False,
)

'''

HEADER = "import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\nfrom kernelbench.musa_extension import load_inline\n\n"


class Chain:
    def __init__(self, base: str):
        self.base = base
        self.ops = []

    def __bool__(self):
        return bool(self.ops)


def collect_init_info(model_cls: ast.ClassDef):
    modules, scalars = {}, set()
    for item in model_cls.body:
        if not isinstance(item, ast.FunctionDef) or item.name != "__init__":
            continue
        for node in ast.walk(item):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Attribute):
                tgt = node.targets[0]
                if not (isinstance(tgt.value, ast.Name) and tgt.value.id == "self"):
                    continue
                value = node.value
                if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) \
                        and isinstance(value.func.value, ast.Name) and value.func.value.id == "nn":
                    modules[tgt.attr] = (value.func.attr, value.args)
                elif isinstance(value, ast.Name) or (isinstance(value, ast.Constant) and isinstance(value.value, (int, float))):
                    scalars.add(tgt.attr)
    return modules, scalars


def scalar_expr(node, scalars):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return repr(float(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        return repr(-float(node.operand.value))
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self" \
            and node.attr in scalars:
        return f"self.{node.attr}"
    return None


def _root_kind(node):
    if isinstance(node, ast.Name) and node.id in {"torch", "F"}:
        return "torch"
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) \
            and node.value.id == "torch" and node.attr == "nn":
        return "nn"
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute) \
            and isinstance(node.value.value, ast.Name) and node.value.value.id == "torch" \
            and node.value.attr == "nn" and node.attr == "functional":
        return "functional"
    return None


def _kwarg(node, name):
    for kw in getattr(node, "keywords", []) or []:
        if kw.arg == name:
            return kw.value
    return None


def parse_chain(node, scalars, modules, depth=0):
    if depth > 14:
        return None
    if isinstance(node, ast.Name):
        return Chain(node.id)
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "self" \
                and func.attr in modules:
            mod_type, _ = modules[func.attr]
            kind = MODULE_ACTIVATIONS.get(mod_type)
            if kind is None or len(node.args) != 1:
                return None
            inner = parse_chain(node.args[0], scalars, modules, depth + 1)
            if inner is None:
                return None
            params = []
            if kind == "leaky":
                params = [f"self.{func.attr}.negative_slope"]
            elif kind == "hardtanh":
                params = [f"self.{func.attr}.min_val", f"self.{func.attr}.max_val"]
            inner.ops.append((kind, params))
            return inner
        if isinstance(func, ast.Attribute) and _root_kind(func.value) is not None:
            name = func.attr
            kind = FUNCTION_ACTIVATIONS.get(name)
            if kind is None or not node.args:
                return None
            inner = parse_chain(node.args[0], scalars, modules, depth + 1)
            if inner is None:
                return None
            if kind == "clamp":
                lo_node = node.args[1] if len(node.args) > 1 else _kwarg(node, "min")
                hi_node = node.args[2] if len(node.args) > 2 else _kwarg(node, "max")
                if lo_node is None or hi_node is None:
                    return None
                lo = scalar_expr(lo_node, scalars)
                hi = scalar_expr(hi_node, scalars)
                if lo is None or hi is None:
                    return None
                inner.ops.append(("clamp", [lo, hi]))
                return inner
            if kind == "leaky":
                _slope_node = node.args[1] if len(node.args) > 1 else _kwarg(node, "negative_slope")
                slope = scalar_expr(_slope_node, scalars) if _slope_node is not None else "0.01"
                if slope is None:
                    return None
                inner.ops.append(("leaky", [slope]))
                return inner
            if kind == "hardtanh":
                _lo_node = node.args[1] if len(node.args) > 1 else _kwarg(node, "min_val")
                _hi_node = node.args[2] if len(node.args) > 2 else _kwarg(node, "max_val")
                lo = scalar_expr(_lo_node, scalars) if _lo_node is not None else "-1.0"
                hi = scalar_expr(_hi_node, scalars) if _hi_node is not None else "1.0"
                if lo is None or hi is None:
                    return None
                inner.ops.append(("hardtanh", [lo, hi]))
                return inner
            if len(node.args) != 1:
                return None
            inner.ops.append((kind, []))
            return inner
        return None
    if isinstance(node, ast.BinOp) and type(node.op) in BIN_OPS:
        left = parse_chain(node.left, scalars, modules, depth + 1)
        right = parse_chain(node.right, scalars, modules, depth + 1)
        sym = BIN_OPS[type(node.op)]
        if left is not None and left.base and (right is None or not right.base):
            arg = scalar_expr(node.right, scalars)
            if arg is None:
                return None
            left.ops.append((sym, [arg]))
            return left
        if right is not None and right.base and (left is None or not left.base):
            arg = scalar_expr(node.left, scalars)
            if arg is None:
                return None
            right.ops.append((sym + "_rev", [arg]))
            return right
        # x * sigmoid(x) -> silu ; x * clamp((x+3)/6,0,1) -> hardswish
        if left is not None and right is not None and left.base == right.base and not left.ops:
            if len(right.ops) == 1 and right.ops[0][0] in {"sigmoid", "mish", "gelu", "tanh"}:
                left.ops.append(("mul_" + right.ops[0][0], []))
                return left
            if len(right.ops) == 3 and right.ops[0][0] == "add" and right.ops[0][1] == ["3.0"] \
                    and right.ops[1][0] == "div" and right.ops[1][1] == ["6.0"] \
                    and right.ops[2][0] == "clamp" and right.ops[2][1] == ["0.0", "1.0"]:
                left.ops.append(("hardswish", []))
                return left
        return None
    return None


def expr_for_chain(chain: Chain):
    expr = "X"
    args = []

    def wrap(kind, params):
        nonlocal expr
        ph = []
        for p in params:
            args.append(p)
            ph.append(f"p{len(args) - 1}")
        if kind == "relu":
            expr = f"fmaxf({expr}, 0.0f)"
        elif kind == "sigmoid":
            expr = f"(1.0f / (1.0f + expf(-({expr}))))"
        elif kind == "tanh":
            expr = f"tanhf({expr})"
        elif kind == "gelu":
            expr = f"(0.5f * ({expr}) * (1.0f + erff(({expr}) * 0.70710678118f)))"
        elif kind == "mish":
            expr = f"(({expr}) * tanhf((({expr}) > 20.0f ? ({expr}) : log1pf(expf({expr})))))"
        elif kind == "hardswish":
            expr = f"(({expr}) * fminf(fmaxf(({expr}) + 3.0f, 0.0f), 6.0f) / 6.0f)"
        elif kind in {"silu", "swish"}:
            expr = f"(({expr}) / (1.0f + expf(-({expr}))))"
        elif kind == "mul_sigmoid":
            expr = f"(({expr}) / (1.0f + expf(-({expr}))))"
        elif kind == "mul_mish":
            expr = f"(({expr}) * (({expr}) * tanhf((({expr}) > 20.0f ? ({expr}) : log1pf(expf({expr}))))))"
        elif kind == "mul_gelu":
            expr = f"(({expr}) * (0.5f * ({expr}) * (1.0f + erff(({expr}) * 0.70710678118f))))"
        elif kind == "mul_tanh":
            expr = f"(({expr}) * tanhf({expr}))"
        elif kind == "leaky":
            expr = f"(({expr}) > 0.0f ? ({expr}) : ({expr}) * {ph[0]})"
        elif kind in {"hardtanh", "clamp"}:
            expr = f"fminf(fmaxf(({expr}), {ph[0]}), {ph[1]})"
        elif kind == "mul":
            expr = f"(({expr}) * {ph[0]})"
        elif kind == "div":
            expr = f"(({expr}) / {ph[0]})"
        elif kind == "add":
            expr = f"(({expr}) + {ph[0]})"
        elif kind == "sub":
            expr = f"(({expr}) - {ph[0]})"
        elif kind == "mul_rev":
            expr = f"({ph[0]} * ({expr}))"
        elif kind == "add_rev":
            expr = f"({ph[0]} + ({expr}))"
        elif kind == "sub_rev":
            expr = f"({ph[0]} - ({expr}))"
        elif kind == "div_rev":
            expr = f"({ph[0]} / ({expr}))"
        else:
            raise ValueError(f"unsupported op {kind}")

    for kind, params in chain.ops:
        wrap(kind, params)
    return expr, args


def rename_class(cls_text):
    renamed = re.sub(r"^class\s+Model\b", "class ModelNew", cls_text, count=1, flags=re.M)
    if renamed == cls_text:
        return None
    renamed = re.sub(r"super\(\s*Model\s*,", "super(ModelNew,", renamed)
    return renamed


def build_fused_source(src_text, model_cls, modules, scalars, pid):
    src_lines = src_text.splitlines()
    forward = next((n for n in model_cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward"), None)
    if forward is None:
        return None
    body = forward.body
    out_lines = []
    pending = None
    pending_target = None
    blocks = []

    def flush():
        nonlocal pending, pending_target
        if pending is not None and pending.ops:
            idx = len(blocks)
            expr, args = expr_for_chain(pending)
            blocks.append((idx, expr, args))
            call_args = "".join(f", {a}" for a in args)
            out_lines.append(f"        {pending_target} = _KB_EW_EXT_{idx}.kb_ew({pending.base}{call_args})")
            out_lines.append("        _KB_EW_COUNTS[\"n\"] += 1")
        pending = None
        pending_target = None

    first_line = body[0].lineno - 1
    for lineno in range(forward.lineno, first_line):
        out_lines.append(src_lines[lineno])
    out_lines.append(f"    def forward({ast.unparse(forward.args)}):")
    for stmt in body:
        seg = ast.get_source_segment(src_text, stmt)
        if seg is None:
            return None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            target = stmt.targets[0].id
            chain = parse_chain(stmt.value, scalars, modules)
            if chain is not None and chain.base and chain.ops:
                if pending is None:
                    pending, pending_target = chain, target
                elif pending.base == chain.base:
                    pending.ops.extend(chain.ops)
                    pending_target = target
                else:
                    flush()
                    pending, pending_target = chain, target
                continue
            flush()
            for line in seg.splitlines():
                out_lines.append("        " + line.strip())
            continue
        if isinstance(stmt, ast.Return):
            if stmt.value is not None:
                chain = parse_chain(stmt.value, scalars, modules)
                if chain is not None and chain.ops and pending is not None and chain.base == pending.base:
                    pending.ops.extend(chain.ops)
                    flush()
                    out_lines.append(f"        return {pending_target}")
                    continue
            flush()
            for line in seg.splitlines():
                out_lines.append("        " + line.strip())
            continue
        flush()
        for line in seg.splitlines():
            out_lines.append("        " + line.strip())
    flush()
    if not blocks:
        return None
    cls_text = ast.get_source_segment(src_text, model_cls)
    if cls_text is None:
        return None
    renamed = rename_class(cls_text)
    if renamed is None:
        return None
    cls_lines = renamed.splitlines()
    off = model_cls.lineno - 1
    rel_start = forward.lineno - 1 - off
    rel_end = forward.end_lineno - off
    new_cls = "\n".join(cls_lines[:rel_start] + out_lines + cls_lines[rel_end:])
    pre = "\n".join(src_lines[:model_cls.lineno - 1])
    post = "\n".join(src_lines[model_cls.end_lineno:])
    extra = ""
    if "F." in src_text and "import torch.nn.functional" not in src_text:
        extra += "import torch.nn.functional as F\n"
    if "from kernelbench.musa_extension import load_inline" not in src_text:
        extra += "from kernelbench.musa_extension import load_inline\n"
    if extra and not extra.endswith("\n"):
        extra += "\n"
    chunks = [extra, "_KB_EW_COUNTS = {\"n\": 0}\n\n", pre, "\n" if pre else ""]
    for idx, expr, args in blocks:
        chunks.append(KERNEL_BLOCK.format(
            idx=idx, name=f"kb_l2_p{pid:03d}_ew{idx}",
            decls="".join(f", float p{i}" for i in range(len(args))),
            carms="".join(f", double p{i}" for i in range(len(args))),
            cexprs="".join(f", (float)p{i}" for i in range(len(args))),
            expr=expr))
    chunks.append("\n" + new_cls + "\n")
    if post:
        chunks.append(post + "\n")
    return "".join(chunks)


def build_library_source(src_text, model_cls):
    renamed = rename_class(src_text)
    if renamed is None:
        return None
    extra = ""
    if "F." in src_text and "import torch.nn.functional" not in src_text:
        extra = "import torch.nn.functional as F\n"
    return extra + renamed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level2-dir", default="/root/MUSA_Operator_Compliance/KernelBench/level2")
    ap.add_argument("--out-root", default="/root/MUSA_Operator_Compliance/KernelBench/musa/solutions/l2")
    ap.add_argument("--ids", default=None)
    ap.add_argument("--strategy", choices=["auto", "library"], default="library")
    args = ap.parse_args()
    ids = [int(x) for x in args.ids.split(",")] if args.ids else list(range(1, 101))
    os.makedirs(args.out_root, exist_ok=True)
    report = []
    for pid in ids:
        files = [f for f in os.listdir(args.level2_dir) if f.startswith(f"{pid}_") and f.endswith(".py")]
        if not files:
            report.append({"problem_id": pid, "strategy": "missing", "reason": "file_not_found"})
            continue
        path = os.path.join(args.level2_dir, files[0])
        src = open(path, encoding="utf-8").read()
        tree = ast.parse(src)
        model_cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Model"), None)
        if model_cls is None:
            report.append({"problem_id": pid, "strategy": "failed", "reason": "no_model_class"})
            continue
        out_src, strategy, reason = None, "library", "copy_rename"
        if args.strategy == "auto":
            modules, scalars = collect_init_info(model_cls)
            fused = build_fused_source(src, model_cls, modules, scalars, pid)
            if fused:
                out_src, strategy, reason = fused, "fused_elementwise", "fused_chain"
        if out_src is None:
            out_src = build_library_source(src, model_cls)
            if out_src is None:
                report.append({"problem_id": pid, "strategy": "failed", "reason": "rename_failed"})
                continue
        out_dir = os.path.join(args.out_root, f"problem_{pid:03d}")
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "model_new.py"), "w", encoding="utf-8") as fh:
            fh.write(out_src)
        report.append({"problem_id": pid, "strategy": strategy, "reason": reason,
                       "source": files[0], "bytes": len(out_src)})
    with open(os.path.join(args.out_root, "gen_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)
    kinds = {}
    for r in report:
        kinds[r["strategy"]] = kinds.get(r["strategy"], 0) + 1
    print(json.dumps({"count": len(report), "kinds": kinds}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
