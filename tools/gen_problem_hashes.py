#!/usr/bin/env python3
"""Generate release/problem_hashes.json from the pinned evaluation repo checkout."""
from __future__ import annotations

import argparse
import glob
import hashlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import strictjson  # noqa: E402


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--eval-repo", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--allow-commit-mismatch", action="store_true")
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    eval_repo = os.path.abspath(args.eval_repo)
    spec = strictjson.load(os.path.join(root, "release", "release_spec.json"))
    expected = spec["identity"]["eval_source_commit"]
    commit = subprocess.run(["git", "-C", eval_repo, "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    if commit != expected and not args.allow_commit_mismatch:
        print(f"eval commit {commit} != spec {expected}", file=sys.stderr)
        return 2
    problems = {}
    for level, total in ((1, 100), (2, 100), (3, 50)):
        for pid in range(1, total + 1):
            hits = sorted(glob.glob(os.path.join(eval_repo, "KernelBench", f"level{level}", f"{pid}_*.py")))
            if not hits:
                print(f"missing problem {level}/{pid}", file=sys.stderr)
                return 2
            path = hits[0]
            problems[f"{level}/{pid}"] = {
                "file": os.path.relpath(path, os.path.join(eval_repo, "KernelBench")).replace(os.sep, "/"),
                "sha256": sha256_file(path),
            }
    out = args.out or os.path.join(root, "release", "problem_hashes.json")
    strictjson.dump(out, {"schema": "kb_musa_problem_hashes/3.0.0",
                          "eval_source_commit": commit, "problems": problems})
    print(f"problems={len(problems)} out={out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
