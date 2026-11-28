#!/usr/bin/env python3
"""Same-device parity run (KB-MUSA v2), delegating to the frozen formal runner.

Parity records are ordinary v2 run records with reference=musa_upstream_parity and
kind=same_device_parity. Formal parity (seed 0) must be written to the formal evidence
root; auxiliary stability seeds should use a separate history evidence root.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--eval-repo", required=True)
    ap.add_argument("--evidence-root", required=True)
    ap.add_argument("--candidate-root", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--identity", default=None)
    args = ap.parse_args()
    cmd = [sys.executable, os.path.join(HERE, "verify_candidate.py"),
           "--root", os.path.abspath(args.root),
           "--eval-repo", os.path.abspath(args.eval_repo),
           "--evidence-root", os.path.abspath(args.evidence_root),
           "--level", "3", "--ids", args.ids,
           "--candidate-root", os.path.abspath(args.candidate_root),
           "--seed", str(args.seed),
           "--reference", "musa_upstream_parity",
           "--timeout", str(args.timeout)]
    if args.identity:
        cmd += ["--identity", os.path.abspath(args.identity)]
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    raise SystemExit(main())
