#!/usr/bin/env python3
"""KB-MUSA v2 formal runner: one bound evidence record per run_id.

Parent process: identity/dependency/dirty checks, per-candidate subprocess with a
hard timeout, record assembly. Child process (--child): torch/MUSA execution and
numeric comparison, returns a JSON payload. All release/evidence JSON is strict.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import platform
import re
import signal
import subprocess
import sys
import time
import traceback
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import strictjson  # noqa: E402

SCHEMA = "kb_musa_run/4.0.0"
PROTOCOL = "kb-musa-v4"
PASS = "candidate_correctness_pass"
MISMATCH = "candidate_correctness_mismatch"
PARITY_PASS = "same_device_parity_pass"
PARITY_MISMATCH = "same_device_parity_mismatch"
RESULTS = {PASS, MISMATCH, PARITY_PASS, PARITY_MISMATCH, "blocked", "unknown", "timeout"}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd: list[str], cwd: str | None = None) -> str:
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=30).stdout
    except Exception:  # noqa: BLE001
        return ""


def git_head(repo: str) -> str:
    return run_cmd(["git", "-C", repo, "rev-parse", "HEAD"]).strip()


def git_dirty(repo: str) -> bool:
    return bool(run_cmd(["git", "-C", repo, "status", "--porcelain"]).strip())


def device_info() -> dict:
    out = run_cmd(["mthreads-gmi", "-q"])
    gmi = run_cmd(["mthreads-gmi"])
    uuid_m = re.search(r"GPU UUID\s*:\s*(\S+)", out)
    name_m = re.search(r"(MTT\s+S\d+\w*)", gmi)
    drv_m = re.search(r"Driver Version:(\S+)", gmi)
    gmi_m = re.search(r"mthreads-gmi:(\S+)", gmi)
    uuid = uuid_m.group(1) if uuid_m else "unknown"
    return {
        "uuid": uuid,
        "device_name": name_m.group(1) if name_m else "unknown",
        "driver": drv_m.group(1) if drv_m else "unknown",
        "mthreads_gmi": gmi_m.group(1) if gmi_m else "unknown",
        "device_instance_id": "gpu-" + hashlib.sha256(uuid.encode()).hexdigest()[:16] if uuid != "unknown" else "unknown",
    }


def snapshot_of(material: dict) -> str:
    return "msnap-" + hashlib.sha256(
        json.dumps(material, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def find_problem(eval_repo: str, level: int, pid: int) -> str | None:
    hits = sorted(glob.glob(os.path.join(eval_repo, "KernelBench", f"level{level}", f"{pid}_*.py")))
    return hits[0] if hits else None


def find_candidate(root: str, pid: int) -> str | None:
    for name in (f"problem_{pid:03d}", f"problem_{pid}"):
        path = os.path.join(root, name, "model_new.py")
        if os.path.isfile(path):
            return path
    return None


def arm_of(candidate_root: str, reference: str) -> str:
    root = candidate_root.rstrip("/")
    if reference == "musa_upstream_parity":
        return "parity-library" if root.endswith("l3_library") else "parity-primary"
    if root.endswith("solutions/level1") or root.endswith("solutions\\level1"):
        return "repair"
    if root.endswith("l3_library"):
        return "library"
    return "primary"


def object_type_of(arm: str) -> str:
    return {"primary": "primary_candidate", "repair": "repair_candidate",
            "library": "library_baseline", "parity-primary": "primary_candidate",
            "parity-library": "library_baseline"}[arm]


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def child_main(args) -> int:
    result = {"ok": False, "error_type": "unknown", "error_detail": ""}
    try:
        import torch
        if args.device == "musa":
            import torchada  # noqa: F401
        device = "musa" if args.device == "musa" else "cpu"

        def set_seed(seed: int) -> None:
            torch.manual_seed(seed)
            if device == "musa":
                torch.musa.manual_seed(seed)

        import importlib.util

        def load(path: str, name: str):
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod

        prob = load(args.problem, f"kb_problem_{abs(hash(args.problem))}")
        cand = load(args.candidate, f"kb_candidate_{abs(hash(args.candidate))}")
        ref_device = "cpu" if args.reference == "cpu_fp32" else device
        set_seed(args.seed)
        init = prob.get_init_inputs()
        ref = prob.Model(*init).eval().to(ref_device)
        set_seed(args.seed)
        cand_model = cand.ModelNew(*init).eval().to(device)
        set_seed(args.seed)
        inputs = prob.get_inputs()
        def move(value, target):
            if torch.is_tensor(value):
                return value.to(target)
            if isinstance(value, (list, tuple)):
                return type(value)(move(v, target) for v in value)
            if isinstance(value, dict):
                return {k: move(v, target) for k, v in value.items()}
            return value

        ref_inputs = [move(x, ref_device) for x in inputs]
        cand_inputs = [move(x, device) for x in inputs]
        with torch.no_grad():
            ref_out = ref(*ref_inputs)
            cand_out = cand_model(*cand_inputs)
            if device == "musa":
                torch.musa.synchronize()

        def collect(out):
            if torch.is_tensor(out):
                return [out], "tensor"
            if isinstance(out, (list, tuple)):
                tensors = []
                for item in out:
                    if not torch.is_tensor(item):
                        raise TypeError(f"unsupported output leaf type: {type(item).__name__}")
                    tensors.append(item)
                return tensors, ("list" if isinstance(out, list) else "tuple")
            raise TypeError(f"unsupported output container: {type(out).__name__}")

        raw_ref, ref_structure = collect(ref_out)
        raw_cand, cand_structure = collect(cand_out)
        output_count = len(raw_cand)
        ref_raw_dtypes = [str(t.dtype) for t in raw_ref]
        cand_raw_dtypes = [str(t.dtype) for t in raw_cand]
        ref_raw_shapes = [list(t.shape) for t in raw_ref]
        cand_raw_shapes = [list(t.shape) for t in raw_cand]
        outputs = [{"dtype": d, "shape": sh} for d, sh in zip(cand_raw_dtypes, cand_raw_shapes)]
        reference_outputs = [{"dtype": d, "shape": sh} for d, sh in zip(ref_raw_dtypes, ref_raw_shapes)]
        structure_match = ref_structure == cand_structure
        count_match = output_count == len(raw_ref) and output_count > 0
        # RAW dtype/shape/structure gate: evaluated BEFORE any dtype-changing conversion.
        dtype_match = count_match and structure_match and ref_raw_dtypes == cand_raw_dtypes
        shape_match = count_match and structure_match and ref_raw_shapes == cand_raw_shapes
        exact_dtypes = set(x for x in (args.exact_dtypes or "").split(",") if x)
        float_dtypes = set(x for x in (args.float_dtypes or "").split(",") if x)
        unsupported = [d for d in cand_raw_dtypes if d not in exact_dtypes and d not in float_dtypes]
        parity = args.reference == "musa_upstream_parity"
        comparison_mode = None
        mismatch_count = None
        first_diff = None
        max_abs = 0.0
        max_abs_bad = False
        ref_scale = 0.0
        nan_counts = {"reference": 0, "candidate": 0}
        inf_counts = {"reference": 0, "candidate": 0}
        worst = {"output_index": None, "flat_index": None, "reference_value": None,
                 "candidate_value": None, "abs_diff": None, "local_reference_abs": None,
                 "tolerance": None, "min_tolerance_margin": None}
        import math

        def finite_max(t):
            v = float(t.abs().max()) if t.numel() else 0.0
            return v if math.isfinite(v) else None

        allclose = bool(count_match and structure_match and dtype_match and shape_match and not unsupported)
        if unsupported:
            allclose = False
            result = (PARITY_MISMATCH if parity else MISMATCH)
            reason = "unsupported output dtype: " + ",".join(unsupported)
        elif count_match and structure_match and dtype_match and shape_match:
            exact = all(d in exact_dtypes for d in cand_raw_dtypes)
            if exact:
                comparison_mode = "exact"
                mismatch_count = 0
                for oi, (a, b) in enumerate(zip(raw_ref, raw_cand)):
                    if tuple(a.shape) != tuple(b.shape):
                        allclose = False
                        continue
                    a_cpu = a.detach().cpu()
                    b_cpu = b.detach().cpu()
                    equal_mask = torch.eq(a_cpu, b_cpu)
                    if not bool(equal_mask.all()):
                        allclose = False
                        neq = (~equal_mask).flatten()
                        flat = int(neq.nonzero()[0])
                        mismatch_count += int((~equal_mask).sum())
                        if first_diff is None:
                            if a_cpu.dim() == 0:
                                idx = ()
                            else:
                                idx = torch.unravel_index(torch.tensor(flat), a.shape)
                            av = a_cpu if a_cpu.dim() == 0 else a_cpu[tuple(int(i) for i in idx)]
                            bv = b_cpu if b_cpu.dim() == 0 else b_cpu[tuple(int(i) for i in idx)]
                            first_diff = {"output_index": oi, "flat_index": flat,
                                          "reference_value": int(av),
                                          "candidate_value": int(bv)}
                    try:
                        d = (a_cpu.to(torch.int64) - b_cpu.to(torch.int64)).abs()
                        m = float(d.max()) if d.numel() else 0.0
                        if math.isfinite(m):
                            max_abs = max(max_abs, m)
                        else:
                            max_abs_bad = True
                    except Exception:  # noqa: BLE001
                        max_abs_bad = True
                if mismatch_count:
                    allclose = False
                result = (PARITY_PASS if parity else PASS) if (allclose and not max_abs_bad) else (
                    PARITY_MISMATCH if parity else MISMATCH)
                reason = "" if result in (PASS, PARITY_PASS) else "exact output mismatch"
            else:
                comparison_mode = "float_tolerance"
                ref_list = [t.detach().float().cpu() for t in raw_ref]
                cand_list = [t.detach().float().cpu() for t in raw_cand]
                for oi, (a, b) in enumerate(zip(ref_list, cand_list)):
                    if tuple(a.shape) != tuple(b.shape):
                        allclose = False
                        continue
                    d = (a - b).abs()
                    m = finite_max(d)
                    if m is None:
                        max_abs_bad = True
                    else:
                        max_abs = max(max_abs, m)
                    ref_scale = max(ref_scale, finite_max(a) or 0.0)
                    nan_counts["reference"] += int(torch.isnan(a).sum())
                    nan_counts["candidate"] += int(torch.isnan(b).sum())
                    inf_counts["reference"] += int(torch.isinf(a).sum())
                    inf_counts["candidate"] += int(torch.isinf(b).sum())
                    try:
                        allclose = allclose and bool(torch.allclose(a, b, atol=args.atol, rtol=args.rtol))
                    except Exception:  # noqa: BLE001
                        allclose = False
                    if a.numel():
                        tol = args.atol + args.rtol * a.abs()
                        margin = tol - d
                        mm = float(margin.min())
                        if worst["min_tolerance_margin"] is None or mm < worst["min_tolerance_margin"]:
                            flat = int(margin.flatten().argmin())
                            if a_cpu.dim() == 0:
                                av = float(a)
                                bv = float(b)
                                dv = float(d)
                                tv = float(tol)
                                refabs = abs(av)
                            else:
                                idx = torch.unravel_index(torch.tensor(flat), a.shape)
                                av = float(a[tuple(int(i) for i in idx)])
                                bv = float(b[tuple(int(i) for i in idx)])
                                dv = float(d.flatten()[flat])
                                tv = float(tol.flatten()[flat])
                                refabs = abs(av)
                            worst = {"output_index": oi, "flat_index": flat,
                                     "reference_value": av if math.isfinite(av) else None,
                                     "candidate_value": bv if math.isfinite(bv) else None,
                                     "abs_diff": dv if math.isfinite(dv) else None,
                                     "local_reference_abs": refabs if math.isfinite(refabs) else None,
                                     "tolerance": tv if math.isfinite(tv) else None,
                                     "min_tolerance_margin": mm if math.isfinite(mm) else None}
                if nan_counts["reference"] or nan_counts["candidate"] or inf_counts["reference"] or inf_counts["candidate"]:
                    allclose = False
                result = (PARITY_PASS if parity else PASS) if (allclose and not max_abs_bad) else (
                    PARITY_MISMATCH if parity else MISMATCH)
                reason = "" if result in (PASS, PARITY_PASS) else "float tolerance mismatch"
        else:
            result = (PARITY_MISMATCH if parity else MISMATCH)
            reason = "output structure/count/dtype/shape mismatch"
        relative_error = None if (comparison_mode != "float_tolerance" or max_abs_bad or max_abs is None) else max_abs / max(ref_scale, 1e-12)
        result_payload = {
            "ok": True,
            "result": result,
            "reason": reason,
            "output_count": output_count,
            "output_structure": cand_structure,
            "reference_output_structure": ref_structure,
            "outputs": outputs,
            "reference_outputs": reference_outputs,
            "raw_dtypes": cand_raw_dtypes,
            "reference_raw_dtypes": ref_raw_dtypes,
            "dtype_conversion": ("exact: none" if comparison_mode == "exact" else
                                 "float() applied after raw dtype/shape gates"),
            "comparison_mode": comparison_mode,
            "mismatch_count": mismatch_count,
            "first_diff": first_diff,
            "structure_match": structure_match,
            "count_match": count_match,
            "dtype_match": dtype_match,
            "shape_match": shape_match,
            "max_abs_diff": None if max_abs_bad else max_abs,
            "relative_error": relative_error,
            "reference_abs_scale": ref_scale if comparison_mode == "float_tolerance" else None,
            "nan_counts": nan_counts,
            "inf_counts": inf_counts,
            "allclose": allclose,
            "worst_error": worst if comparison_mode == "float_tolerance" else None,
            "environment": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "torch_musa": getattr(getattr(torch, "musa", None), "__version__", "unknown") if device == "musa" else "cpu",
                "hostname": platform.node(),
            },
        }
        try:
            import torchada as _t  # noqa: F401
            import torchada

            pkg = os.path.dirname(os.path.abspath(torchada.__file__))
            files = {}
            for name in sorted(os.listdir(pkg)):
                path = os.path.join(pkg, name)
                if os.path.isfile(path) and name.endswith(".py"):
                    files[f"torchada/{name}"] = sha256_file(path)
            result_payload["torchada_files"] = files
        except Exception:  # noqa: BLE001
            result_payload["torchada_files"] = {}
        strictjson.dump(args.result, result_payload)
        return 0
    except Exception as exc:  # noqa: BLE001
        result.update({"ok": False, "error_type": type(exc).__name__,
                       "error_detail": f"{exc}\n{traceback.format_exc()[-2000:]}"})
        try:
            strictjson.dump(args.result, result)
        except Exception:  # noqa: BLE001
            pass
        return 1


def parent_main(args) -> int:
    root = os.path.abspath(args.root)
    eval_repo = os.path.abspath(args.eval_repo)
    if not os.path.isfile(os.path.join(eval_repo, "src", "kernelbench", "correctness.py")):
        print(f"invalid eval repo: {eval_repo}", file=sys.stderr)
        return 2
    spec = strictjson.load(os.path.join(root, "release", "release_spec.json"))
    contract = strictjson.load(os.path.join(root, "release", "correctness_contract.json"))
    contract_atol = float(contract["tolerance"]["atol"])
    exact_dtypes = ",".join(contract.get("output_policy", {}).get("exact_dtypes", []))
    float_dtypes = ",".join(contract.get("output_policy", {}).get("float_dtypes", []))
    contract_rtol = float(contract["tolerance"]["rtol"])
    formal = not args.diagnostic
    if args.atol is not None and (args.atol != contract_atol or args.rtol != contract_rtol):
        if formal:
            print("atol/rtol must equal the frozen contract in formal mode", file=sys.stderr)
            return 2
    if formal and args.allow_eval_mismatch:
        print("--allow-eval-mismatch is a diagnostic-only switch", file=sys.stderr)
        return 2
    if formal and args.allow_dirty:
        print("--allow-dirty is a diagnostic-only switch", file=sys.stderr)
        return 2
    if formal and args.kb_commit:
        print("--kb-commit is a diagnostic-only switch", file=sys.stderr)
        return 2
    expected_upstream = spec["identity"]["upstream_source_commit"]
    expected_eval = spec["identity"]["eval_source_commit"]
    eval_commit = git_head(eval_repo)
    if eval_commit != expected_eval and not (args.diagnostic and args.allow_eval_mismatch):
        print(f"eval commit {eval_commit} != spec {expected_eval}", file=sys.stderr)
        return 2
    identity_path = args.identity or os.path.join(root, "release", "release_identity.json")
    identity = strictjson.load(identity_path) if os.path.isfile(identity_path) else None
    kb_commit = git_head(root)
    if not kb_commit and args.diagnostic:
        kb_commit = args.kb_commit or ((identity or {}).get("kb_commit") or "0" * 40)
    if not kb_commit:
        print("cannot determine KB commit", file=sys.stderr)
        return 2
    kb_dirty = git_dirty(root)
    eval_dirty = git_dirty(eval_repo)
    if (kb_dirty or eval_dirty) and not (args.diagnostic and args.allow_dirty):
        print(f"dirty tree: kb={kb_dirty} eval={eval_dirty} (pass --allow-dirty to override)",
              file=sys.stderr)
        return 2
    dev = device_info()
    runner_sha = sha256_file(os.path.abspath(__file__))
    contract_sha = sha256_file(os.path.join(root, "release", "correctness_contract.json"))
    deps = {
        "runner": runner_sha,
        "contract": contract_sha,
        "spec": sha256_file(os.path.join(root, "release", "release_spec.json")),
        "eval_correctness": sha256_file(os.path.join(eval_repo, "src", "kernelbench", "correctness.py")),
        "eval_musa_extension": sha256_file(os.path.join(eval_repo, "src", "kernelbench", "musa_extension.py")),
    }
    for rel in ("tools/kb_ops_lib.py", "tools/gen_l2_ops.py", "tools/gen_l3.py",
                "tools/cellid.py", "tools/strictjson.py", "tools/validate_release.py",
                "tools/build_manifest.py", "release/problem_hashes.json"):
        path = os.path.join(root, rel)
        if os.path.isfile(path):
            deps[rel] = sha256_file(path)
    os.makedirs(args.evidence_root, exist_ok=True)
    ids = [int(x) for x in args.ids.split(",")] if args.ids else list(
        range(args.start, (args.end or args.start) + 1))
    arm = arm_of(args.candidate_root, args.reference)
    failures = 0
    for pid in ids:
        problem = find_problem(eval_repo, args.level, pid)
        candidate = find_candidate(args.candidate_root, pid)
        if problem is None or candidate is None:
            print(f"missing problem/candidate for {args.level}/{pid}", file=sys.stderr)
            failures += 1
            continue
        run_id = uuid.uuid4().hex
        rec_dir = os.path.join(args.evidence_root, "runs", run_id)
        os.makedirs(rec_dir, exist_ok=False)
        child_path = os.path.join(rec_dir, ".child.json")
        cmd = [sys.executable, os.path.abspath(__file__), "--child",
               "--candidate", candidate, "--problem", problem,
               "--seed", str(args.seed), "--device", args.device,
               "--reference", args.reference, "--result", child_path,
               "--atol", str(contract_atol if formal else (args.atol if args.atol is not None else contract_atol)),
               "--rtol", str(contract_rtol if formal else (args.rtol if args.rtol is not None else contract_rtol)),
               "--exact-dtypes", exact_dtypes, "--float-dtypes", float_dtypes]
        env = dict(os.environ, KB_EVAL_REPO=eval_repo)
        env["PYTHONPATH"] = os.path.join(eval_repo, "src") + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        started = now()
        timed_out = False
        exit_code = None
        stderr = ""
        child_out = os.path.join(rec_dir, ".child.out")
        child_err = os.path.join(rec_dir, ".child.err")
        out_fh = open(child_out, "w", encoding="utf-8")
        err_fh = open(child_err, "w", encoding="utf-8")
        proc = subprocess.Popen(cmd, env=env, stdout=out_fh, stderr=err_fh,
                                text=True, start_new_session=True)
        try:
            proc.communicate(timeout=args.timeout)
            exit_code = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:  # noqa: BLE001
                pass
            proc.communicate()
            exit_code = proc.returncode
        out_fh.close()
        err_fh.close()
        stderr = ""
        try:
            with open(child_err, encoding="utf-8") as fh:
                stderr = fh.read()
        except Exception:  # noqa: BLE001
            pass
        finished = now()
        child = strictjson.load(child_path) if os.path.isfile(child_path) else None
        if timed_out:
            result, reason, error_type = "timeout", "candidate execution exceeded timeout", "timeout"
            detail = f"timeout={args.timeout}s"
        elif child is None:
            result, reason, error_type = "blocked", "child produced no result", "child_failed"
            detail = (stderr or "")[-2000:]
        elif not child.get("ok"):
            result, reason, error_type = "blocked", child.get("error_detail", "")[:400], child.get("error_type", "error")
            detail = child.get("error_detail", "")
        else:
            result = child["result"]
            reason = "" if result in (PASS, PARITY_PASS) else "metrics/gates failed"
            error_type = ""
            detail = ""
        child_env = (child or {}).get("environment", {})
        material = {
            "device_uuid": dev["uuid"], "device_name": dev["device_name"], "driver": dev["driver"],
            "mthreads_gmi": dev["mthreads_gmi"], "python": child_env.get("python", platform.python_version()),
            "torch": child_env.get("torch", "unknown"), "torch_musa": child_env.get("torch_musa", "unknown"),
        }
        snapshot = snapshot_of(material)
        if result not in RESULTS:
            result, reason, error_type = "unknown", f"unexpected child result {result!r}", "protocol"
        if formal and result in (PASS, PARITY_PASS):
            if not ((child or {}).get("dtype_match") is True and (child or {}).get("shape_match") is True
                    and (child or {}).get("structure_match") is True and (child or {}).get("count_match") is True):
                result, reason, error_type = "unknown", "pass without raw structure/dtype gates", "gate"
        if identity is not None:
            if identity.get("device_instance_id") != dev["device_instance_id"]:
                result, reason = "blocked", f"device mismatch: {dev['device_instance_id']} != {identity.get('device_instance_id')}"
                error_type = "environment_mismatch"
            elif identity.get("snapshot_id") != snapshot:
                result, reason = "blocked", f"snapshot mismatch: {snapshot} != {identity.get('snapshot_id')}"
                error_type = "environment_mismatch"
        deps.update((child or {}).get("torchada_files", {}) or {})
        record = {
            "schema": SCHEMA,
            "protocol_version": PROTOCOL,
            "run_id": run_id,
            "kind": "same_device_parity" if args.reference == "musa_upstream_parity" else "candidate",
            "level": args.level,
            "problem_id": pid,
            "arm": arm,
            "object_type": object_type_of(arm),
            "candidate_path": os.path.relpath(candidate, root).replace(os.sep, "/"),
            "candidate_sha256": sha256_file(candidate),
            "problem_file": os.path.basename(problem),
            "problem_sha256": sha256_file(problem),
            "evidence_code_commit": kb_commit,
            "eval_source_commit": eval_commit,
            "upstream_source_commit": expected_upstream,
            "formal": formal,
            "runner_sha256": runner_sha,
            "dependency_hashes": deps,
            "contract_sha256": contract_sha,
            "seed": args.seed,
            "input_transform": "none",
            "reference": args.reference,
            "device_name": dev["device_name"],
            "device_instance_id": dev["device_instance_id"],
            "snapshot_id": snapshot,
            "environment": {
                "python": child_env.get("python", platform.python_version()),
                "torch": child_env.get("torch", "unknown"),
                "torch_musa": child_env.get("torch_musa", "unknown"),
                "driver": dev["driver"],
                "mthreads_gmi": dev["mthreads_gmi"],
                "hostname": child_env.get("hostname", platform.node()),
            },
            "started_at": started,
            "finished_at": finished,
            "result": result,
            "reason": reason,
            "error_type": error_type,
            "error_detail": detail[:4000],
            "dirty": {"kb": kb_dirty, "eval": eval_dirty},
            "allow_dirty": bool(args.allow_dirty),
            "output_count": (child or {}).get("output_count", 0),
            "outputs": (child or {}).get("outputs", []),
            "reference_outputs": (child or {}).get("reference_outputs", []),
            "dtype_match": (child or {}).get("dtype_match"),
            "shape_match": (child or {}).get("shape_match"),
            "max_abs_diff": (child or {}).get("max_abs_diff"),
            "relative_error": (child or {}).get("relative_error"),
            "reference_abs_scale": (child or {}).get("reference_abs_scale"),
            "nan_counts": (child or {}).get("nan_counts"),
            "inf_counts": (child or {}).get("inf_counts"),
            "allclose": (child or {}).get("allclose"),
            "tolerance": {"atol": contract_atol, "rtol": contract_rtol,
                          "contract_sha256": contract_sha},
            "comparison_mode": (child or {}).get("comparison_mode"),
            "mismatch_count": (child or {}).get("mismatch_count"),
            "first_diff": (child or {}).get("first_diff"),
            "batch_id": args.batch_id or "unbatched",
            "output_structure": (child or {}).get("output_structure"),
            "reference_output_structure": (child or {}).get("reference_output_structure"),
            "raw_dtypes": (child or {}).get("raw_dtypes"),
            "reference_raw_dtypes": (child or {}).get("reference_raw_dtypes"),
            "structure_match": (child or {}).get("structure_match"),
            "count_match": (child or {}).get("count_match"),
            "worst_error": (child or {}).get("worst_error"),
            "contract_id": contract.get("protocol_version", PROTOCOL),
            "device_mode": args.device,
            "child_exit_code": exit_code,
            "child_stderr_tail": (stderr or "")[-1000:] if child is None else "",
        }
        record_path = os.path.join(rec_dir, "record.json")
        strictjson.dump(record_path, record)
        if result not in (PASS, PARITY_PASS):
            failures += 1
        print(json.dumps({"level": args.level, "problem_id": pid, "arm": arm, "seed": args.seed,
                          "result": result, "run_id": run_id}, ensure_ascii=False), flush=True)
    return 0 if failures == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--eval-repo", default=os.environ.get("KB_EVAL_REPO"))
    ap.add_argument("--evidence-root", required=False)
    ap.add_argument("--level", type=int, choices=[1, 2, 3])
    ap.add_argument("--ids")
    ap.add_argument("--from", dest="start", type=int)
    ap.add_argument("--to", dest="end", type=int)
    ap.add_argument("--candidate-root", required=False)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reference", choices=["cpu_fp32", "musa_upstream_parity"], default="cpu_fp32")
    ap.add_argument("--device", choices=["musa", "cpu"], default="musa")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--atol", type=float, default=None)
    ap.add_argument("--rtol", type=float, default=None)
    ap.add_argument("--diagnostic", action="store_true",
                    help="non-formal diagnostics only; records are marked formal=false")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--allow-eval-mismatch", action="store_true")
    ap.add_argument("--identity", default=None)
    ap.add_argument("--kb-commit", default=None,
                    help="diagnostic-only override; formal mode requires git HEAD")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--candidate")
    ap.add_argument("--problem")
    ap.add_argument("--result")
    ap.add_argument("--exact-dtypes", default="torch.int64,torch.int32,torch.int16,torch.int8,torch.uint8,torch.bool")
    ap.add_argument("--float-dtypes", default="torch.float32")
    ap.add_argument("--batch-id", default=None)
    args = ap.parse_args()
    if args.child:
        return child_main(args)
    if not args.eval_repo:
        print("--eval-repo (or KB_EVAL_REPO) is required", file=sys.stderr)
        return 2
    if not args.evidence_root:
        print("--evidence-root is required", file=sys.stderr)
        return 2
    if not args.level or not args.candidate_root:
        print("--level and --candidate-root are required", file=sys.stderr)
        return 2
    return parent_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
