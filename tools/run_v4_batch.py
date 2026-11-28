#!/usr/bin/env python3
"""Run one KB-MUSA v4 verification batch and persist its raw logs.

The batch wrapper never hides failures: stdout/stderr, command, env id, git/GPU
snapshots and the parsed run ids are written to <evidence>/batches/<batch_id>/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import strictjson  # noqa: E402


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd, cwd=None):
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=60).stdout
    except Exception:  # noqa: BLE001
        return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--eval-repo", required=True)
    ap.add_argument("--evidence-root", required=True)
    ap.add_argument("--batch-id", default=None)
    ap.add_argument("--level", type=int, required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--candidate-root", required=True)
    ap.add_argument("--reference", default="cpu_fp32")
    ap.add_argument("--timeout", type=int, default=1800)
    args = ap.parse_args()
    batch_id = args.batch_id or uuid.uuid4().hex[:12]
    batch_dir = os.path.join(args.evidence_root, "batches", batch_id)
    os.makedirs(batch_dir, exist_ok=True)
    stdout_path = os.path.join(batch_dir, "stdout.log")
    stderr_path = os.path.join(batch_dir, "stderr.log")
    cmd = [sys.executable, os.path.join(HERE, "verify_candidate.py"),
           "--root", os.path.abspath(args.root), "--eval-repo", os.path.abspath(args.eval_repo),
           "--evidence-root", os.path.abspath(args.evidence_root),
           "--level", str(args.level), "--ids", args.ids, "--seed", str(args.seed),
           "--candidate-root", os.path.abspath(args.candidate_root),
           "--reference", args.reference, "--timeout", str(args.timeout),
           "--batch-id", batch_id]
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    git_status = {
        "head": run_cmd(["git", "-C", args.root, "rev-parse", "HEAD"]).strip(),
        "status": run_cmd(["git", "-C", args.root, "status", "--porcelain"]),
        "eval_head": run_cmd(["git", "-C", args.eval_repo, "rev-parse", "HEAD"]).strip(),
        "eval_status": run_cmd(["git", "-C", args.eval_repo, "status", "--porcelain"]),
    }
    gpu_state = run_cmd(["mthreads-gmi"])
    process_state = run_cmd(["bash", "-lc", "ps -eo pid,etime,pcpu,cmd | grep -E 'verify_candidate|runtime_kernel' | grep -v grep"])
    with open(stdout_path, "w", encoding="utf-8", newline="\n") as out, \
            open(stderr_path, "w", encoding="utf-8", newline="\n") as err:
        proc = subprocess.run(cmd, stdout=out, stderr=err, text=True)
        exit_code = proc.returncode
    finished = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    run_ids = []
    with open(stdout_path, encoding="utf-8") as fh:
        for line in fh:
            try:
                payload = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            if isinstance(payload, dict) and payload.get("run_id"):
                run_ids.append(payload["run_id"])
    payload = {
        "schema": "kb_musa_batch/4.0.0",
        "protocol_version": "kb-musa-v4",
        "batch_id": batch_id,
        "command": cmd,
        "cwd": os.getcwd(),
        "env_id": "KB_EVAL_REPO=%s" % args.eval_repo,
        "run_ids": run_ids,
        "exit_code": exit_code,
        "started_at": started,
        "finished_at": finished,
        "stdout_path": os.path.relpath(stdout_path, args.evidence_root).replace(os.sep, "/"),
        "stderr_path": os.path.relpath(stderr_path, args.evidence_root).replace(os.sep, "/"),
        "stdout_sha256": sha256_file(stdout_path),
        "stderr_sha256": sha256_file(stderr_path),
        "git_status": git_status,
        "gpu_state": {"raw": gpu_state[:4000]},
        "process_state": {"raw": process_state[:4000]},
    }
    strictjson.dump(os.path.join(batch_dir, "batch.json"), payload)
    print(json.dumps({"batch_id": batch_id, "run_ids": len(run_ids),
                      "exit_code": exit_code}, ensure_ascii=False))
    return 0 if exit_code == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
