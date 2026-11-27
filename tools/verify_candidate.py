#!/usr/bin/env python3
"""Verify an existing MUSA candidate (``model_new.py``) against the upstream KernelBench problem.

RW-07 prerequisite tool (see reports/2026-11-25_DSH_KB_MUSA_CONCENTRATED_REWORK_GUIDE.md 搂KB-RW-07):

  * loads the upstream problem file and the candidate ``model_new.py``;
  * builds the CPU fp32 reference from the upstream ``Model`` + ``get_inputs``;
  * runs the candidate on the MUSA device and compares with the shared KernelBench
    ``compare_outputs`` helper;
  * writes one bound evidence record per problem into a private root.

Evidence record (schema ``kb_musa_candidate/1.0.0``) binds: problem sha256, candidate
sha256, runner sha256, snapshot id, device name/instance, python/torch/torch_musa
versions, seed, tolerance source, timing protocol, timestamps and exit status.

This tool never writes inside the public repository; it is read-only w.r.t. it.
It does NOT upgrade any ``port_status``: it only reports ``candidate_correctness_*``
so the status change stays a reviewed decision.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import re
import signal
import subprocess
import sys
import time
import traceback

import torch

REPO = os.environ.get("KB_EVAL_REPO") or os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(REPO, "src"))

import torchada  # noqa: E402,F401  (routes torch.cuda -> torch.musa)

try:
    from kernelbench.correctness import compare_outputs  # noqa: E402
    _IMPORT_ERR = None
except Exception as _exc:  # noqa: BLE001
    compare_outputs = None
    _IMPORT_ERR = _exc

SCHEMA = "kb_musa_candidate/1.0.0"


class _Timeout(Exception):
    pass


def _alarm(signum, frame):  # noqa: ARG001
    raise _Timeout()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def device_instance_id() -> str | None:
    try:
        out = subprocess.run(["mthreads-gmi", "-q"], capture_output=True, text=True, timeout=30).stdout
    except Exception:  # noqa: BLE001
        return None
    m = re.search(r"GPU UUID\s*:\s*(\S+)", out)
    return "gpu-" + hashlib.sha256(m.group(1).encode()).hexdigest()[:16] if m else None


def load_module(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def find_problem(level: int, pid: int) -> str:
    folder = os.path.join(REPO, "KernelBench", f"level{level}")
    for name in sorted(os.listdir(folder)):
        if name.endswith(".py") and name.split("_")[0].isdigit() and int(name.split("_")[0]) == pid:
            return os.path.join(folder, name)
    raise FileNotFoundError(f"no upstream problem file for level {level} id {pid}")


def cast_inputs(inputs):
    return [x.to(torch.float32) if (torch.is_tensor(x) and x.is_floating_point()) else x for x in inputs]


def run_compare(out, ref, tolerance):
    if isinstance(out, (tuple, list)) and not all(torch.is_tensor(x) for x in out):
        return False, None, "non-tensor element in output container"
    if not torch.is_tensor(out) and not isinstance(out, (tuple, list)):
        return False, None, f"non-tensor output: {type(out).__name__}"
    ref_for_cmp = ref if isinstance(ref, (tuple, list)) else ref
    return compare_outputs(out, ref_for_cmp, tolerance)


def verify_one(level: int, pid: int, args) -> dict:
    rec = {
        "schema": SCHEMA,
        "level": level,
        "problem_id": pid,
        "mode": "port-candidate",
        "implementation_kind": "musa_extension",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "runner_sha256": sha256_file(os.path.abspath(__file__)),
        "hostname": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_musa": getattr(__import__("torch_musa"), "__version__", None),
        "device_name": torch.musa.get_device_name(0) if torch.musa.is_available() else None,
        "device_instance_id": device_instance_id(),
        "snapshot_id": args.snapshot,
        "seed": args.seed,
        "input_transform": args.input_transform,
        "seed_semantics": ("official KernelBench parity: torch.manual_seed(seed) immediately before "
                           "get_init_inputs / Model / get_inputs / ModelNew; device RNG re-seeded too"),
        "tolerance": {"atol": args.atol, "rtol": args.rtol, "max_abs_error": float("inf"),
                      "source": "pilot-compat-atol-rtol"},
        "timing_protocol": {"warmup": args.warmup, "trials": args.trials, "flush_mb": args.flush_mb,
                            "statistic": "pilot-flat-median", "version": "v2-pilot"},
        "exclusive_gpu_lock": False,
    }
    try:
        problem_path = find_problem(level, pid)
        rec["problem_file"] = os.path.basename(problem_path)
        rec["problem_sha256"] = sha256_file(problem_path)
        cand_path = None
        for _name in (f"problem_{pid:03d}", f"problem_{pid}"):
            _p = os.path.join(args.candidate_root, _name, "model_new.py")
            if os.path.isfile(_p):
                cand_path = _p
                break
        if cand_path is None:
            cand_path = os.path.join(args.candidate_root, f"problem_{pid:03d}", "model_new.py")
        rec["candidate_path"] = os.path.relpath(cand_path, REPO)
        rec["candidate_sha256"] = sha256_file(cand_path)

        upstream = load_module(problem_path, f"kb_l{level}_{pid}_upstream")
        cand = load_module(cand_path, f"kb_l{level}_{pid}_candidate")
        if not hasattr(cand, "ModelNew"):
            raise AttributeError("candidate has no ModelNew")

        torch.manual_seed(args.seed)
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(args.cpu_timeout)
        # Official KernelBench parity: set_seed(seed) immediately before EACH
        # construction (init inputs, reference model, inputs, candidate model).
        init_inputs = upstream.get_init_inputs()
        torch.manual_seed(args.seed)
        ref_model = upstream.Model(*init_inputs).eval()
        torch.manual_seed(args.seed)
        inputs = cast_inputs(upstream.get_inputs())
        if args.input_transform == "shift":
            inputs = [x - 0.5 if (torch.is_tensor(x) and x.is_floating_point()) else x for x in inputs]
        elif args.input_transform == "scale":
            inputs = [x * 2.0 - 1.0 if (torch.is_tensor(x) and x.is_floating_point()) else x for x in inputs]
        with torch.no_grad():
            ref = ref_model(*inputs)
        signal.alarm(0)

        torch.manual_seed(args.seed)
        try:
            torch.musa.manual_seed(args.seed)
        except Exception:  # noqa: BLE001 - RNG seeding is best-effort on device
            pass
        cand_model = cand.ModelNew(*init_inputs).eval().cuda()
        dev_inputs = [x.cuda() if torch.is_tensor(x) else x for x in inputs]
        with torch.no_grad():
            out = cand_model(*dev_inputs)
        torch.cuda.synchronize()

        tolerance = {"atol": args.atol, "rtol": args.rtol, "max_abs_error": float("inf")}
        ok, max_abs, message = run_compare(out, ref, tolerance)
        try:
            _counts = getattr(cand, "_KB_EW_COUNTS", None)
            if isinstance(_counts, dict):
                rec["kernel_invocations"] = int(_counts.get("n", 0))
        except Exception:  # noqa: BLE001
            pass
        rec["max_abs_diff"] = max_abs
        rec["allclose"] = bool(ok)
        if torch.is_tensor(out) and torch.is_tensor(ref):
            rec["output_dtype"] = str(out.dtype).replace("torch.", "")
            rec["ref_dtype"] = str(ref.dtype).replace("torch.", "")
            rec["dtype_match"] = bool(out.dtype == ref.dtype)
        rec["result"] = "candidate_correctness_pass" if ok else "candidate_correctness_mismatch"
        if message:
            rec["message"] = message[:300]

        if args.trials > 0:
            try:
                for _ in range(args.warmup):
                    cand_model(*dev_inputs)
                torch.cuda.synchronize()
                buf = torch.empty(int(args.flush_mb * 1024 * 1024 // 4), dtype=torch.float32,
                                  device="cuda") if args.flush_mb else None
                starts = [torch.cuda.Event(enable_timing=True) for _ in range(args.trials)]
                ends = [torch.cuda.Event(enable_timing=True) for _ in range(args.trials)]
                for i in range(args.trials):
                    if buf is not None:
                        buf.zero_()
                    starts[i].record()
                    cand_model(*dev_inputs)
                    ends[i].record()
                torch.cuda.synchronize()
                ms = [s.elapsed_time(e) for s, e in zip(starts, ends)]
                rec["timing"] = {"trials": args.trials, "all_ms": [round(x, 4) for x in ms],
                                 "median_ms": sorted(ms)[len(ms) // 2]}
            except Exception as exc:  # noqa: BLE001 - timing is not a correctness signal
                rec["timing_error"] = f"{type(exc).__name__}: {str(exc)[:120]}"
    except _Timeout:
        rec["result"] = "blocked"
        rec["error"] = f"cpu_ref_timeout_{args.cpu_timeout}s"
    except Exception as exc:  # noqa: BLE001
        msg = str(exc)
        tag = "compile_error" if "compile" in msg.lower() or "build" in msg.lower() else type(exc).__name__
        rec["result"] = "blocked"
        rec["error"] = f"{tag}: {msg[:200]}"
        rec["trace"] = traceback.format_exc()[-600:]
    finally:
        signal.alarm(0)
        rec["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        try:
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
    return rec


def atomic_write_json(path: str, payload: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--ids", help="comma separated problem ids; omit with --from/--to")
    ap.add_argument("--from", dest="start", type=int)
    ap.add_argument("--to", dest="end", type=int)
    ap.add_argument("--candidate-root", default=None,
                    help="default: <repo>/KernelBench/level<level>_musa")
    ap.add_argument("--out", required=True)
    ap.add_argument("--snapshot", default="unknown")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--input-transform", choices=["none", "shift", "scale"], default="none",
                    help="audit-only input transform applied to floating point inputs")
    ap.add_argument("--atol", type=float, default=1e-2)
    ap.add_argument("--rtol", type=float, default=1e-2)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--flush-mb", type=int, default=0)
    ap.add_argument("--cpu-timeout", type=int, default=600)
    ap.add_argument("--eval-repo", default=None,
                    help="path to the evaluation repository (overrides KB_EVAL_REPO); re-execs with the env set")
    args = ap.parse_args()

    if args.eval_repo:
        target = os.path.abspath(args.eval_repo)
        if target != os.path.abspath(REPO):
            env = dict(os.environ, KB_EVAL_REPO=target)
            os.execvpe(sys.executable, [sys.executable, os.path.abspath(__file__)] + sys.argv[1:], env)
    if compare_outputs is None:
        raise SystemExit(
            f"cannot import kernelbench.correctness from {os.path.join(REPO, 'src')} ({_IMPORT_ERR}); "
            "pass --eval-repo <path> or set KB_EVAL_REPO")

    args.candidate_root = args.candidate_root or os.path.join(REPO, "KernelBench", f"level{args.level}_musa")
    out_dir = os.path.abspath(args.out)
    if out_dir.startswith(os.path.abspath(REPO) + os.sep):
        raise SystemExit("refusing to write inside the public repo")
    os.makedirs(out_dir, exist_ok=True)

    if args.ids:
        ids = [int(x) for x in args.ids.split(",") if x.strip()]
    elif args.start is not None:
        ids = list(range(args.start, (args.end or args.start) + 1))
    else:
        raise SystemExit("provide --ids or --from/--to")

    index = []
    for pid in ids:
        rec = verify_one(args.level, pid, args)
        atomic_write_json(os.path.join(out_dir, f"l{args.level}_cand_{pid:03d}.json"), rec)
        index.append({k: rec.get(k) for k in ("level", "problem_id", "result", "error",
                                              "max_abs_diff", "allclose", "candidate_sha256")})
        print(json.dumps(index[-1], ensure_ascii=False), flush=True)
    index_path = os.path.join(out_dir, f"index_l{args.level}_cand.json")
    merged = {}
    if os.path.exists(index_path):
        try:
            for row in json.load(open(index_path, encoding="utf-8")):
                merged[int(row["problem_id"])] = row
        except Exception:  # noqa: BLE001 - rebuild instead of failing on a stale index
            merged = {}
    for row in index:
        merged[int(row["problem_id"])] = row
    atomic_write_json(index_path, [merged[k] for k in sorted(merged)])
    passed = sum(1 for r in index if r["result"] == "candidate_correctness_pass")
    print(f"SUMMARY level={args.level} pass={passed}/{len(index)}", flush=True)
    return 0 if passed == len(index) else 1


if __name__ == "__main__":
    sys.exit(main())
