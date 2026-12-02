"""CLI that builds and evaluates one KernelBench-MUSA candidate."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from pathlib import Path

from .audit import run_isolated, worker_environment
from .candidate import CandidateValidationError, load_candidate
from .dataset import get_task
from .extension import ExtensionBuildError, build_extension

def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)

def verify_reference_record(manifest_path: Path, level: int, problem_id: int, source_sha256: str) -> tuple[dict, str]:
    raw = manifest_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        manifest = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid reference audit manifest: {exc}") from exc
    if manifest.get("complete") is not True:
        raise ValueError("Reference audit must have complete=true")
    matches = [record for record in manifest.get("results", [])
               if record.get("level") == level and record.get("problem_id") == problem_id]
    if len(matches) != 1:
        raise ValueError(f"Reference audit must contain exactly one L{level}/P{problem_id} record")
    record = matches[0]
    if record.get("source_sha256") != source_sha256:
        raise ValueError("Reference audit record was produced from a different official source hash")
    if record.get("status") != "supported":
        raise ValueError(f"Reference audit status is {record.get('status')!r}; only supported references can be scored")
    if record.get("fallback_check", {}).get("status") == "cpu_work_observed":
        raise ValueError("Reference audit observed CPU fallback; this task cannot be scored")
    return record, digest

def _write_failure(out: Path, *, failure_type: str, failure_stage: str, exception: str, message: str, **extra) -> int:
    result = {
        "schema_version": 1, "status": "failed", "compiled": False, "loaded": False, "correct": False,
        "failure_type": failure_type, "failure_stage": failure_stage,
        "failure_exception": exception, "failure_message": message[:6000],
        **extra,
    }
    atomic_json(out / "result.json", result)
    print(json.dumps({"status": result["status"], "failure_stage": failure_stage,
                      "failure_type": failure_type}), flush=True)
    return 1

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--task", required=True, help="Task as LEVEL:PROBLEM, e.g. 1:19")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--reference-audit-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--compile-timeout", type=float, default=900)
    parser.add_argument("--worker-timeout", type=float, default=300)
    parser.add_argument("--max-jobs", type=int, default=2)
    parser.add_argument("--input-trials", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--atol", type=float, default=1e-3)
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--boundary-cases", action="store_true",
                        help="run task-specific finite edge inputs before official timing")
    args = parser.parse_args(argv)
    try:
        task_match = re.fullmatch(r"([123]):([1-9][0-9]*)", args.task)
        if not task_match:
            parser.error("--task must use LEVEL:PROBLEM, for example 1:19")
        level, problem_id = map(int, task_match.groups())
        if args.compile_timeout <= 0 or args.worker_timeout <= 0 or args.max_jobs < 1:
            parser.error("timeouts and max-jobs must be positive")
        if args.input_trials < 1 or args.warmup < 1 or args.repeats < 1:
            parser.error("input-trials, warmup, and repeats must be positive")
        if args.atol < 0 or args.rtol < 0:
            parser.error("tolerances must be non-negative")
        task = get_task(args.root, level, problem_id)
        audit_record, audit_sha256 = verify_reference_record(
            args.reference_audit_manifest.resolve(), level, problem_id, task.source_sha256
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    output = args.output_dir.resolve()
    if output.exists():
        parser.error("output directory already exists; use a new directory to preserve run artifacts")
    output.mkdir(parents=True)
    started = time.time()
    candidate_path = args.candidate.resolve()
    try:
        candidate = load_candidate(candidate_path)
    except CandidateValidationError as exc:
        return _write_failure(output, failure_type="candidate_static_rejection", failure_stage="static",
                             exception=type(exc).__name__, message=str(exc),
                             level=level, problem_id=problem_id, source_sha256=task.source_sha256)
    except OSError as exc:
        return _write_failure(output, failure_type="candidate_read_error", failure_stage="static",
                             exception=type(exc).__name__, message=str(exc),
                             level=level, problem_id=problem_id, source_sha256=task.source_sha256)

    candidate_snapshot = output / "candidate.py"
    reference_snapshot = output / "reference.py"
    shutil.copyfile(candidate_path, candidate_snapshot)
    shutil.copyfile(task.path, reference_snapshot)
    base_record = {
        "schema_version": 1, "level": level, "problem_id": problem_id,
        "source_sha256": task.source_sha256, "candidate_sha256": candidate.source_sha256,
        "candidate_static_valid": True, "reference_audit_sha256": audit_sha256,
        "reference_audit_status": audit_record["status"], "settings": {
            "input_trials": args.input_trials, "warmup": args.warmup, "repeats": args.repeats,
            "seed": args.seed, "atol": args.atol, "rtol": args.rtol,
            "compile_timeout": args.compile_timeout, "worker_timeout": args.worker_timeout,
            "max_jobs": args.max_jobs, "boundary_cases": args.boundary_cases,
        },
    }
    atomic_json(output / "run.json", {**base_record, "started_at_unix": started})

    try:
        artifact = build_extension(candidate, args.cache_root.resolve(),
                                   timeout=args.compile_timeout, max_jobs=args.max_jobs)
    except ExtensionBuildError as exc:
        if exc.log_path and exc.log_path.is_file():
            shutil.copyfile(exc.log_path, output / "build.log")
        return _write_failure(output, failure_type=exc.failure_type, failure_stage=exc.failure_stage,
                             exception=type(exc).__name__, message=str(exc),
                             **base_record, build_log=str(exc.log_path) if exc.log_path else None)
    except (OSError, ValueError, TypeError) as exc:
        return _write_failure(output, failure_type="musa_builder_error", failure_stage="compile",
                             exception=type(exc).__name__, message=str(exc), **base_record)

    shutil.copyfile(artifact.log_path, output / "build.log")
    shutil.copyfile(artifact.library_path, output / "extension.so")
    atomic_json(output / "build.json", artifact.as_dict())
    job = {
        "level": level, "problem_id": problem_id, "source_sha256": task.source_sha256,
        "candidate_sha256": candidate.source_sha256, "task_source": str(reference_snapshot),
        "candidate_path": str(candidate_snapshot), "extension_path": str(artifact.library_path),
        "extension_module_name": artifact.module_name, "extension_cache_key": artifact.cache_key,
        "seed": args.seed, "input_trials": args.input_trials, "warmup": args.warmup,
        "repeats": args.repeats, "atol": args.atol, "rtol": args.rtol,
        "boundary_cases": args.boundary_cases,
    }
    job_path, result_path = output / "job.json", output / "worker_result.json"
    atomic_json(job_path, job)
    env = worker_environment(args.cache_root.resolve())
    outcome = run_isolated(
        [sys.executable, "-B", "-m", "kernelbench.candidate_worker", str(job_path), str(result_path)],
        env=env, log_path=output / "worker.log", timeout=args.worker_timeout, cwd=output,
    )
    if outcome["timed_out"]:
        worker_result = {"status": "failed", "compiled": True, "loaded": False, "correct": False,
                         "failure_stage": "runtime", "failure_type": "candidate_worker_timeout",
                         "failure_exception": "TimeoutExpired",
                         "failure_message": f"Candidate worker exceeded {args.worker_timeout:g}s"}
    elif not result_path.is_file():
        worker_result = {"status": "failed", "compiled": True, "loaded": False, "correct": False,
                         "failure_stage": "runtime", "failure_type": "candidate_worker_crash",
                         "failure_exception": "WorkerExit",
                         "failure_message": f"Worker exited {outcome['returncode']} without a result"}
    else:
        worker_result = json.loads(result_path.read_text(encoding="utf-8"))
    result = {**base_record, **artifact.as_dict(), **worker_result,
              "compiled": True, "build_log": str(output / "build.log"),
              "worker_log": str(output / "worker.log"),
              "artifact_dir": str(output), "returncode": outcome["returncode"],
              "timed_out": outcome["timed_out"], "finished_at_unix": time.time(),
              "wall_seconds": time.time() - started}
    atomic_json(output / "result.json", result)
    print(json.dumps({"status": result["status"], "compiled": result["compiled"],
                      "correct": result["correct"], "speedup": result.get("speedup")}), flush=True)
    return 0 if result.get("correct") else 1

if __name__ == "__main__":
    raise SystemExit(main())
