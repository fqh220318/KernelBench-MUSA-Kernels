"""Sequential reference audit with one bounded subprocess per official task."""

from __future__ import annotations

import argparse
import collections
import fcntl
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from .dataset import get_task, list_tasks
from .fallback import fallback_warnings

_SECRET_NAME = re.compile(r"(?:^|_)(?:API_KEY|API_BASE|BASE_URL|KEY|TOKEN|SECRET|ACCESS_KEY|PASSWORD|CREDENTIAL|ENV_FILE)(?:_|$)", re.I)


def worker_environment(cache_root):
    env = {k: v for k, v in os.environ.items() if not _SECRET_NAME.search(k)}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(Path(__file__).resolve().parents[1]),
               TORCH_EXTENSIONS_DIR=str(cache_root / "extensions"), TMPDIR=str(cache_root / "tmp"))
    return env


def run_isolated(command, *, env, log_path, timeout, cwd):
    """Kill the entire worker group on timeout; stream logs to disk, not RAM."""
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, env=env, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            return {"returncode": process.wait(timeout=timeout), "timed_out": False}
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            return {"returncode": process.returncode, "timed_out": True}


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def select_tasks(root, levels=None, ids=None, explicit=None):
    if explicit:
        if levels or ids:
            raise ValueError("--tasks cannot be combined with --levels or --problem-ids")
        tasks = []
        for item in explicit:
            match = re.fullmatch(r"([123]):([1-9][0-9]*)", item)
            if not match:
                raise ValueError("Task IDs must use LEVEL:PROBLEM, for example 2:12")
            tasks.append(get_task(root, *map(int, match.groups())))
        if len({(t.level,t.problem_id) for t in tasks}) != len(tasks):
            raise ValueError("Duplicate selected task")
        return tasks
    tasks = [t for t in list_tasks(root) if (not levels or t.level in levels) and (not ids or t.problem_id in ids)]
    if ids and set(ids) - {t.problem_id for t in tasks}:
        raise ValueError("One or more requested problem IDs do not exist")
    return tasks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--levels", type=int, nargs="+", choices=[1,2,3])
    parser.add_argument("--problem-ids", type=int, nargs="+")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--input-trials", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--snapshot-limit-mib", type=int, default=64)
    parser.add_argument("--stability-atol", type=float, default=1e-3)
    parser.add_argument("--stability-rtol", type=float, default=1e-3)
    args = parser.parse_args(argv)
    if min(args.input_trials, args.repeats) < 1 or args.warmup < 1 or args.timeout <= 0 or args.snapshot_limit_mib < 0:
        parser.error("trials/repeats/warmup/timeout must be positive and snapshot limit non-negative")
    import math
    if not all(math.isfinite(x) and x >= 0 for x in (args.stability_atol, args.stability_rtol)):
        parser.error("Stability tolerances must be finite and non-negative")
    tasks = select_tasks(args.root, args.levels, args.problem_ids, args.tasks)
    if not tasks:
        parser.error("No tasks selected")
    out = args.output_dir.resolve()
    if out.exists():
        parser.error("Output directory already exists; choose a new directory to preserve previous evidence")
    out.mkdir(parents=True)
    cache = args.cache_root.resolve()
    for directory in [cache, cache/'tmp', cache/'extensions']:
        directory.mkdir(parents=True, exist_ok=True)
    with (cache / "reference_audit.lock").open("a+") as lock_handle:
        try:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another reference audit is holding this cache lock")
        return _execute_audit(args, tasks, parser, out, cache)


def _execute_audit(args, tasks, parser, out, cache):
    driver = subprocess.run(["mthreads-gmi"], capture_output=True, text=True, timeout=15)
    if driver.returncode != 0 or "No running processes found" not in driver.stdout:
        parser.error("MUSA device is busy or idle state cannot be verified; no workers started")
    env = worker_environment(cache)
    os.environ["GIT_OPTIONAL_LOCKS"] = "0"
    settings = {k:v for k,v in vars(args).items() if not isinstance(v, Path)}
    package_root = Path(__file__).parent
    auditor_hashes = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in package_root.glob('*.py')}
    snapshot = out / "auditor_source" / "kernelbench"
    snapshot.mkdir(parents=True)
    for source in package_root.glob("*.py"):
        (snapshot / source.name).write_bytes(source.read_bytes())
    env["PYTHONPATH"] = str(snapshot.parent)
    manifest = {"schema_version":1, "started_at_unix":time.time(), "settings":settings,
                "auditor_sha256":auditor_hashes, "python_executable":sys.executable,
                "driver_at_launch":driver.stdout, "selected_tasks":[[t.level,t.problem_id] for t in tasks],
                "results":[], "complete":False,
                "limitations":["Native backend internals are not proven CPU-free", "Bounded output snapshots; skipped checks are explicit"]}
    atomic_json(out/'manifest.json', manifest)
    for task in tasks:
        task_dir = out/f'l{task.level}p{task.problem_id}'
        task_dir.mkdir()
        job = {"level":task.level,"problem_id":task.problem_id,"source_path":str(task.path),
               "source_sha256":task.source_sha256,"seed":args.seed,"input_trials":args.input_trials,
               "warmup":args.warmup,"repeats":args.repeats,"snapshot_limit_bytes":args.snapshot_limit_mib*1024*1024,
               "stability_atol":args.stability_atol,"stability_rtol":args.stability_rtol}
        atomic_json(task_dir/'job.json',job)
        result_path = task_dir/'result.json'
        outcome = run_isolated([sys.executable,'-B','-m','kernelbench.audit_worker',str(task_dir/'job.json'),str(result_path)],
                               env=env,log_path=task_dir/'worker.log',timeout=args.timeout,cwd=task_dir)
        if outcome['timed_out']:
            result = {"status":"resource_error","failure_type":"timeout","failure_message":f"Worker exceeded {args.timeout}s"}
        elif not result_path.is_file():
            result = {"status":"runtime_error","failure_type":"worker_crash","failure_message":f"Worker exited {outcome['returncode']} without a result"}
        else:
            result = json.loads(result_path.read_text())
            if result.get('status')=='supported' and outcome['returncode'] != 0:
                result.update(status='runtime_error',failure_type='worker_exit_error')
        warnings = fallback_warnings((task_dir/"worker.log").read_text(errors="replace"))
        if warnings:
            result.setdefault("fallback_check", {})["log_warnings"] = warnings
            if result.get("status") == "supported":
                result.update(status="diagnostic", failure_type="cpu_fallback_warning", failure_message="Backend emitted CPU fallback warning")
        result.update(level=task.level, problem_id=task.problem_id, source_sha256=task.source_sha256, **outcome)
        atomic_json(result_path,result)
        manifest['results'].append(result)
        manifest['status_counts']=dict(collections.Counter(r['status'] for r in manifest['results']))
        atomic_json(out/'manifest.json',manifest)
        print(json.dumps({"level":task.level,"problem_id":task.problem_id,"status":result['status'],"failure_type":result.get('failure_type')}),flush=True)
    manifest.update(complete=True,finished_at_unix=time.time())
    atomic_json(out/'manifest.json',manifest)
    print(json.dumps({'completed':len(tasks),'status_counts':manifest['status_counts']}),flush=True)
    return 0 if all(r['status']=='supported' for r in manifest['results']) else 1


if __name__ == '__main__':
    raise SystemExit(main())
