#!/usr/bin/env python3
"""Generate environment.lock.json and recoverable package lists (KB-MUSA v2)."""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import strictjson  # noqa: E402


def run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return f"unavailable: {exc}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--eval-repo", required=True)
    ap.add_argument("--conda-env", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if not args.conda_env:
        args.conda_env = os.environ.get("CONDA_PREFIX", "")
    if not args.conda_env:
        raise SystemExit("--conda-env or CONDA_PREFIX is required")
    root = os.path.abspath(args.root)
    identity = strictjson.load(os.path.join(root, "release", "release_identity.json"))
    spec = strictjson.load(os.path.join(root, "release", "release_spec.json"))
    conda_explicit = run(["conda", "list", "--explicit", "-p", args.conda_env])
    pip_freeze = run([os.path.join(args.conda_env, "bin", "python"), "-m", "pip", "freeze"])
    with open(os.path.join(root, "environment.conda-explicit.txt"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(conda_explicit + "\n")
    with open(os.path.join(root, "environment.pip-freeze.txt"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(pip_freeze + "\n")
    lock = {
        "schema": "kb_musa_environment_lock/2.0.0",
        "protocol_version": "kb-musa-v2",
        "kb_commit": identity["kb_commit"],
        "eval_source_commit": identity["eval_source_commit"],
        "upstream_source_commit": identity["upstream_source_commit"],
        "device_instance_id": identity["device_instance_id"],
        "snapshot_id": identity["snapshot_id"],
        "device_model": spec["environment"]["device_model"],
        "python": identity["environment"]["python"],
        "torch": identity["environment"]["torch"],
        "torch_musa": identity["environment"]["torch_musa"],
        "driver": identity["environment"]["driver"],
        "mthreads_gmi": identity["environment"]["mthreads_gmi"],
        "hostname": identity["environment"]["hostname"],
        "conda_env": os.path.basename(args.conda_env.rstrip("/")),
        "einops": run([os.path.join(args.conda_env, "bin", "python"), "-c",
                       "import einops; print(einops.__version__)"]) or "unknown",
        "jsonschema": run([os.path.join(args.conda_env, "bin", "python"), "-c",
                           "import importlib.metadata as m; print(m.version('jsonschema'))"]) or "unknown",
        "recovery": {
            "conda": "conda create -p <env> --file environment.conda-explicit.txt (or conda install --file)",
            "pip": "pip install -r environment.pip-freeze.txt",
            "note": "container image digest is not exposed on this host; Python/torch/torch_musa/driver and conda explicit lists are the recoverable archive",
        },
        "files": ["environment.conda-explicit.txt", "environment.pip-freeze.txt"],
    }
    out = args.out or os.path.join(root, "environment.lock.json")
    strictjson.dump(out, lock)
    print(f"lock={out} conda_lines={len(conda_explicit.splitlines())} pip_lines={len(pip_freeze.splitlines())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
