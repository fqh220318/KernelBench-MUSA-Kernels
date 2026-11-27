#!/usr/bin/env python3
"""Generate L2 MUSA candidates where heavy ops stay library and every other op is a custom kernel.

Expression-compiler approach: each forward statement is translated into calls of the
generic MUSA kernel library (kb_ops_lib.py).  Statements that cannot be translated
(e.g. conv/linear/pool/bmm) are kept as library calls.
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

UNARY = {"relu": 0, "sigmoid": 1, "tanh": 2, "gelu": 3, "mish": 4, "hardswish": 5, "silu": 6,
         "swish": 6, "softplus": 9, "exp": 10, "log": 11, "sqrt": 12, "abs": 13}
MODULE_ACT = {"ReLU": 0, "Sigmoid": 1, "Tanh": 2, "GELU": 3, "Mish": 4, "Hardswish": 5, "SiLU": 6,
              "LeakyReLU": 8, "Hardtanh": 7}
RED_OPS = {"sum": 0, "mean": 1, "min": 2, "max": 3}
BIN_OPS = {ast.Add: 0, ast.Sub: 1, ast.Mult: 2, ast.Div: 3}
PLUMBING = {"view", "reshape", "unsqueeze", "squeeze", "transpose", "permute", "clone", "detach",
            "contiguous", "T", "flatten", "ravel", "squeeze_", "expand", "to"}


class Ctx:
    def __init__(self):
        self.lines = []
        self.n = 0
        self.kernels = 0

    def temp(self):
        self.n += 1
        return f"_t{self.n}"

    def emit(self, line):
        self.lines.append("        " + line)

    def kernel(self, expr):
        self.kernels += 1
        return expr


def num(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        return -float(node.operand.value)
    return None


class Gen:
    def __init__(self, src_text, tree, model_cls, pid):
        self.src = src_text
        self.tree = tree
        self.cls = model_cls
        self.pid = pid
        self.modules = {}
        self.scalar_attrs = set()
        self.tensor_attrs = set()
        self.global_scalars = {}
        self.forward_args = set()
        self.tensors = set()
        self._scan()

    def _scan(self):
        for node in self.tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                v = num(node.value)
                if v is not None:
                    self.global_scalars[node.targets[0].id] = v
        for item in self.cls.body:
            if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                for node in ast.walk(item):
                    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Attribute):
                        tgt = node.targets[0]
                        if not (isinstance(tgt.value, ast.Name) and tgt.value.id == "self"):
                            continue
                        value = node.value
                        if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) \
                                and isinstance(value.func.value, ast.Name) and value.func.value.id == "nn":
                            self.modules[tgt.attr] = (value.func.attr, value.args)
                        elif isinstance(value, ast.Name) or (isinstance(value, ast.Constant) and isinstance(value.value, (int, float))):
                            if num(value) is not None or isinstance(value, ast.Name):
                                self.scalar_attrs.add(tgt.attr)
                        elif isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) \
                                and isinstance(value.func.value, ast.Name):
                            self.tensor_attrs.add(tgt.attr)  # nn.Parameter / torch.*
                        else:
                            self.tensor_attrs.add(tgt.attr)
            if isinstance(item, ast.FunctionDef) and item.name == "forward":
                self.fwd = item
                for a in item.args.args[1:]:
                    self.forward_args.add(a.arg)
        self.tensors |= self.forward_args

    # ---------- scalar helpers ----------
    def scalar(self, node):
        if num(node) is not None:
            return repr(num(node))
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self" \
                and node.attr in self.scalar_attrs:
            return f"self.{node.attr}"
        if isinstance(node, ast.Name) and node.id in self.global_scalars:
            return repr(self.global_scalars[node.id])
        return None

    def dims(self, node):
        if node is None:
            return None
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return [int(node.value)]
        if isinstance(node, (ast.Tuple, ast.List)):
            out = []
            for e in node.elts:
                if isinstance(e, ast.Constant) and isinstance(e.value, int):
                    out.append(int(e.value))
                else:
                    return None
            return out
        return None

    # ---------- expression compiler ----------
    def compile(self, node):
        """Return (expression_text, is_tensor); emits kernel lines into ctx."""
        c = self.ctx
        if isinstance(node, ast.Constant):
            raise ValueError("bare constant")
        if isinstance(node, ast.Name):
            if node.id in self.tensors:
                return node.id, True
            s = self.scalar(node)
            if s is not None:
                return s, False
            with open("/tmp/l2_gen_unknown.log", "a") as fh:
                fh.write(f"p{self.pid}: unknown name {node.id}\n")
            raise ValueError(f"unknown name {node.id}")
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "self":
                if node.attr in self.scalar_attrs:
                    return f"self.{node.attr}", False
                return f"self.{node.attr}", True
            expr, _ = self.compile(node.value)
            if node.attr == "T" or node.attr in PLUMBING:
                return f"{expr}.{node.attr}", True
            raise ValueError(f"unknown attr {node.attr}")
        if isinstance(node, ast.BinOp) and type(node.op) in BIN_OPS:
            left, lt = self._safe(node.left)
            right, rt = self._safe(node.right)
            op = BIN_OPS[type(node.op)]
            if lt and rt:
                t = c.temp()
                c.emit(f"{t} = {c.kernel('_KB.kb_binary')}({left}, {right}, {op})")
                return t, True
            if lt and not rt:
                s = right
                if op == 2:   # * scalar
                    t = c.temp(); c.emit(f"{t} = {c.kernel('_KB.kb_scale')}({left}, {s}, 0.0)"); return t, True
                if op == 0:   # + scalar
                    t = c.temp(); c.emit(f"{t} = {c.kernel('_KB.kb_scale')}({left}, 1.0, {s})"); return t, True
                if op == 1:   # tensor - scalar
                    t = c.temp(); c.emit(f"{t} = {c.kernel('_KB.kb_scale')}({left}, 1.0, -({s}))"); return t, True
                if op == 3:   # tensor / scalar
                    t = c.temp(); c.emit(f"{t} = {c.kernel('_KB.kb_scale')}({left}, 1.0 / float({s}), 0.0)"); return t, True
            if rt and not lt:
                s = left
                if op == 2:   # scalar * tensor
                    t = c.temp(); c.emit(f"{t} = {c.kernel('_KB.kb_scale')}({right}, {s}, 0.0)"); return t, True
                if op == 0:   # scalar + tensor
                    t = c.temp(); c.emit(f"{t} = {c.kernel('_KB.kb_scale')}({right}, 1.0, {s})"); return t, True
                if op == 1:   # scalar - tensor
                    t = c.temp(); c.emit(f"{t} = {c.kernel('_KB.kb_scale')}({right}, -1.0, {s})"); return t, True
            raise ValueError("unsupported binop shape")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            expr, is_t = self.compile(node.operand)
            if is_t:
                t = c.temp(); c.emit(f"{t} = {c.kernel('_KB.kb_scale')}({expr}, -1.0, 0.0)"); return t, True
            return f"-({expr})", False
        if isinstance(node, ast.Call):
            return self._call(node)
        if isinstance(node, ast.Subscript):
            inner = node.value
            if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute) \
                    and inner.func.attr in {"min", "max"}:
                first, _ = self._arg(inner.args[0])
                return self._reduction(inner.func.attr, [first], inner)
            raise ValueError("unsupported subscript")
        raise ValueError(f"unsupported node {type(node).__name__}")

    def _safe(self, node):
        try:
            return self.compile(node)
        except ValueError:
            s = self.scalar(node)
            if s is not None:
                return s, False
            raise

    def _arg(self, node, default=None):
        try:
            return self.compile(node)
        except ValueError:
            if default is not None:
                return default
            raise

    def _int_arg(self, node, default=None):
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return str(int(node.value))
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
            return f"self.{node.attr}"
        if isinstance(node, ast.Name) and node.id in self.global_scalars and float(self.global_scalars[node.id]).is_integer():
            return str(int(self.global_scalars[node.id]))
        return self._scalar_arg(node, default)

    def _scalar_arg(self, node, default=None):
        s = self.scalar(node)
        if s is not None:
            return s
        expr, is_t = self.compile(node)
        if not is_t:
            return expr
        if default is not None:
            return default
        raise ValueError("expected scalar")

    def _call(self, node):
        c = self.ctx
        func = node.func
        # self.<module>(...)
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "self" \
                and func.attr in self.modules:
            mtype, margs = self.modules[func.attr]
            name = func.attr
            arg = node.args[0] if node.args else None
            if mtype in MODULE_ACT and arg is not None:
                x, _ = self._arg(arg)
                code = MODULE_ACT[mtype]
                p0 = p1 = "0.0"
                if mtype == "LeakyReLU":
                    p0 = f"self.{name}.negative_slope"
                elif mtype == "Hardtanh":
                    p0, p1 = f"self.{name}.min_val", f"self.{name}.max_val"
                t = c.temp()
                c.emit(f"{t} = {c.kernel('_KB.kb_unary')}({x}, {code}, {p0}, {p1})")
                return t, True
            if mtype in {"BatchNorm1d", "BatchNorm2d", "BatchNorm3d"}:
                x, _ = self._arg(arg)
                t = c.temp()
                c.emit(f"{t} = {c.kernel('_KB.kb_batch_norm')}({x}, self.{name}.running_mean, "
                       f"self.{name}.running_var, self.{name}.weight, self.{name}.bias, self.{name}.eps)")
                return t, True
            if mtype == "GroupNorm":
                x, _ = self._arg(arg)
                t = c.temp()
                c.emit(f"{t} = {c.kernel('_KB.kb_group_norm')}({x}, self.{name}.weight, self.{name}.bias, "
                       f"self.{name}.num_groups, self.{name}.eps)")
                return t, True
            if mtype.startswith("InstanceNorm"):
                x, _ = self._arg(arg)
                t = c.temp()
                c.emit(f"{t} = {c.kernel('_KB.kb_instance_norm')}({x}, self.{name}.weight, self.{name}.bias, "
                       f"self.{name}.eps)")
                return t, True
            if mtype == "Dropout" or mtype == "Identity":
                return self._arg(arg)
            # library heavy module: emit as-is
            args = []
            for a in node.args:
                expr, is_t = self._arg(a)
                args.append(expr)
            call = f"self.{name}({', '.join(args)})"
            t = c.temp()
            c.emit(f"{t} = {call}")
            return t, True
        # method call on a tensor: x.<op>(...)
        if isinstance(func, ast.Attribute) and _root_kind(func.value) is None and func.attr in PLUMBING:
            base, _ = self._arg(func.value)
            args = []
            for a in node.args:
                try:
                    e, _ = self.compile(a)
                    args.append(e)
                except ValueError:
                    args.append(ast.unparse(a))
            return f"{base}.{func.attr}({', '.join(args)})", True
        if isinstance(func, ast.Attribute) and _root_kind(func.value) is None \
                and func.attr in {"softmax", "sum", "mean", "min", "max", "logsumexp"}:
            base, _ = self._arg(func.value)
            return self._reduction(func.attr, [base], node, obj=base)
        # torch/F functions
        if isinstance(func, ast.Attribute):
            name = func.attr
            root = func.value
            kind = None
            if isinstance(root, ast.Name) and root.id in {"torch", "F"}:
                kind = "torch"
            elif isinstance(root, ast.Attribute) and isinstance(root.value, ast.Name) and root.value.id == "torch" \
                    and root.attr == "nn":
                kind = "nn"
            elif isinstance(root, ast.Attribute) and isinstance(root.value, ast.Attribute) \
                    and isinstance(root.value.value, ast.Name) and root.value.value.id == "torch" \
                    and root.value.attr == "nn" and root.attr == "functional":
                kind = "functional"
            if kind is not None:
                return self._function(name, node)
        raise ValueError("unsupported call")

    def _reduction(self, name, pos, node, obj=None):
        c = self.ctx
        if name == "softmax":
            dim_node = node.args[1] if len(node.args) > 1 else _kw(node, "dim")
            dim = self._int_arg(dim_node) if dim_node is not None else "1"
            x = obj if obj is not None else pos[0]
            t = c.temp(); c.emit(f"{t} = {c.kernel('_KB.kb_softmax')}({x}, {dim})"); return t, True
        dim_node = node.args[1] if len(node.args) > 1 else _kw(node, "dim")
        keep_node = node.args[2] if len(node.args) > 2 else _kw(node, "keepdim")
        keep = "False"
        if keep_node is not None:
            if isinstance(keep_node, ast.Constant) and isinstance(keep_node.value, bool):
                keep = "True" if keep_node.value else "False"
            else:
                keep = ast.unparse(keep_node)
        x = obj if obj is not None else pos[0]
        if name == "logsumexp":
            dim = self._int_arg(dim_node) if dim_node is not None else "1"
            t = c.temp(); c.emit(f"{t} = {c.kernel('_KB.kb_logsumexp')}({x}, {dim}, {keep})"); return t, True
        dims = self.dims(dim_node) if dim_node is not None else None
        if dims is None:
            raise ValueError("reduce needs int dims")
        t = c.temp()
        c.emit(f"{t} = {c.kernel('_KB.kb_reduce')}({x}, {tuple(dims)!r}, {keep}, {RED_OPS[name]})")
        return t, True

    def _function(self, name, node):
        c = self.ctx
        if name in UNARY and len(node.args) == 1:
            x, _ = self._arg(node.args[0])
            t = c.temp(); c.emit(f"{t} = {c.kernel('_KB.kb_unary')}({x}, {UNARY[name]}, 0.0, 0.0)"); return t, True
        if name in {"clamp", "hardtanh"}:
            x, _ = self._arg(node.args[0])
            if name == "clamp":
                lo = node.args[1] if len(node.args) > 1 else _kw(node, "min")
                hi = node.args[2] if len(node.args) > 2 else _kw(node, "max")
            else:
                lo = node.args[1] if len(node.args) > 1 else _kw(node, "min_val")
                hi = node.args[2] if len(node.args) > 2 else _kw(node, "max_val")
            p0 = self._scalar_arg(lo) if lo is not None else "float('-inf')"
            p1 = self._scalar_arg(hi) if hi is not None else "float('inf')"
            t = c.temp(); c.emit(f"{t} = {c.kernel('_KB.kb_unary')}({x}, 7, {p0}, {p1})"); return t, True
        if name == "leaky_relu":
            x, _ = self._arg(node.args[0])
            slope = node.args[1] if len(node.args) > 1 else _kw(node, "negative_slope")
            p0 = self._scalar_arg(slope) if slope is not None else "0.01"
            t = c.temp(); c.emit(f"{t} = {c.kernel('_KB.kb_unary')}({x}, 8, {p0}, 0.0)"); return t, True
        if name in {"softmax", "logsumexp", "sum", "mean"}:
            first, _ = self._arg(node.args[0])
            return self._reduction(name, [first], node)
        if name in {"min", "max"} and len(node.args) >= 2:
            a, _ = self._arg(node.args[0])
            b, _ = self._arg(node.args[1])
            t = c.temp(); c.emit(f"{t} = {c.kernel('_KB.kb_binary')}({a}, {b}, {4 if name == 'min' else 5})")
            return t, True
        if name in {"multiply", "add", "sub", "subtract", "div", "divide"} and len(node.args) == 2:
            a, at = self._arg(node.args[0])
            b, bt = self._arg(node.args[1])
            op = {"multiply": 2, "add": 0, "sub": 1, "subtract": 1, "div": 3, "divide": 3}[name]
            if at and bt:
                t = c.temp(); c.emit(f"{t} = {c.kernel('_KB.kb_binary')}({a}, {b}, {op})"); return t, True
            raise ValueError("binary with scalar")
        if name in {"tensor", "ones", "zeros", "empty", "rand", "randn", "arange"}:
            expr = ast.unparse(node)
            t = c.temp(); c.emit(f"{t} = {expr}"); return t, True
        # library torch function
        args = []
        for a in node.args:
            try:
                e, _ = self.compile(a)
                args.append(e)
            except ValueError:
                args.append(ast.unparse(a))
        expr = ast.unparse(node)
        t = c.temp(); c.emit(f"{t} = {expr}"); return t, True

    # ---------- forward generation ----------
    def build(self):
        c = self.ctx = Ctx()
        body = self.fwd.body
        first = body[0].lineno
        lines = []
        fwd_start = self.fwd.lineno - 1
        if first - 1 > fwd_start + 1:
            pass
        for stmt in body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                target = stmt.targets[0].id
                if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                    continue  # docstring
                snap = (len(c.lines), c.n, c.kernels)
                try:
                    expr, is_t = self.compile(stmt.value)
                    c.emit(f"{target} = {expr}")
                    if is_t:
                        self.tensors.add(target)
                    continue
                except Exception:  # noqa: BLE001 - roll back partial output, keep library statement
                    del c.lines[snap[0]:]
                    c.n, c.kernels = snap[1], snap[2]
                    seg = ast.get_source_segment(self.src, stmt)
                    c.emit(seg)
                    self.tensors.add(target)
                    continue
            if isinstance(stmt, ast.Return):
                if stmt.value is None:
                    c.emit("return")
                    continue
                snap = (len(c.lines), c.n, c.kernels)
                try:
                    expr, _ = self.compile(stmt.value)
                    c.emit(f"return {expr}")
                except Exception:  # noqa: BLE001
                    del c.lines[snap[0]:]
                    c.n, c.kernels = snap[1], snap[2]
                    c.emit(f"return {ast.unparse(stmt.value)}")
                continue
            seg = ast.get_source_segment(self.src, stmt)
            c.emit(seg)
        if c.kernels == 0:
            return None
        fwd_header = f"    def forward({ast.unparse(self.fwd.args)}):"
        c.lines = [fwd_header] + c.lines
        src_lines = self.src.splitlines()
        pre = "\n".join(src_lines[:self.cls.lineno - 1])
        post = "\n".join(src_lines[self.cls.end_lineno:])
        cls_text = ast.get_source_segment(self.src, self.cls)
        renamed = re.sub(r"^class\s+Model\b", "class ModelNew", cls_text, count=1, flags=re.M)
        renamed = re.sub(r"super\(\s*Model\s*,", "super(ModelNew,", renamed)
        cls_lines = renamed.splitlines()
        off = self.cls.lineno - 1
        rel_start = self.fwd.lineno - 1 - off
        rel_end = self.fwd.end_lineno - off
        new_cls = "\n".join(cls_lines[:rel_start] + c.lines + cls_lines[rel_end:])
        extra = ""
        if "F." in self.src and "import torch.nn.functional" not in self.src:
            extra += "import torch.nn.functional as F\n"
        header = "import torch\nimport torch.nn as nn\n" + extra + \
                 "from kernelbench.musa_extension import load_inline\n\n"
        body_text = "\n".join(c.lines)
        used = sorted(set(re.findall(r"_KB\.(kb_[a-z_]+)\(", body_text)))
        if not used:
            return None
        src = KB_HEADER + "".join(KB_BLOCKS[name] for name in used)
        kernel_src = ('_KB_SRC = r"""' + src + '"""\n\n_KB = load_inline(\n'
                      f'    name="kb_l2ops_p{self.pid:03d}",\n    cpp_sources=_KB_SRC,\n'
                      f'    functions={used!r},\n    verbose=False,\n)\n\n')
        return header + kernel_src + pre + "\n" + new_cls + "\n" + post + "\n"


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
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "nn":
        return "nn"
    return None


def _kw(node, name):
    for kw in getattr(node, "keywords", []) or []:
        if kw.arg == name:
            return kw.value
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level2-dir", default="/root/MUSA_Operator_Compliance/KernelBench/level2")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--ids", required=True)
    args = ap.parse_args()
    ids = [int(x) for x in args.ids.split(",")]
    os.makedirs(args.out_root, exist_ok=True)
    report = []
    for pid in ids:
        files = [f for f in os.listdir(args.level2_dir) if f.startswith(f"{pid}_") and f.endswith(".py")]
        if not files:
            report.append({"problem_id": pid, "strategy": "missing"})
            continue
        path = os.path.join(args.level2_dir, files[0])
        src = open(path, encoding="utf-8").read()
        tree = ast.parse(src)
        cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Model"), None)
        if cls is None:
            report.append({"problem_id": pid, "strategy": "failed", "reason": "no_model"})
            continue
        gen = Gen(src, tree, cls, pid)
        out = gen.build()
        if out is None:
            report.append({"problem_id": pid, "strategy": "failed", "reason": "no_kernel"})
            continue
        d = os.path.join(args.out_root, f"problem_{pid:03d}")
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, "model_new.py"), "w", encoding="utf-8").write(out)
        report.append({"problem_id": pid, "strategy": "ops", "kernels": gen.ctx.kernels,
                       "bytes": len(out)})
    json.dump(report, open(os.path.join(args.out_root, "gen_report_ops.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({"count": len(report),
                      "ok": sum(1 for r in report if r["strategy"] == "ops"),
                      "failed": [r["problem_id"] for r in report if r["strategy"] != "ops"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
