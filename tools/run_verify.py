#!/usr/bin/env python3
"""Launcher for tools/verify_candidate.py that fixes the evaluation-repo path.

The official verifier is frozen for v1 (its SHA-256 is bound into every evidence
record). This launcher accepts ``--eval-repo`` (or KB_EVAL_REPO) and execs the frozen
verifier with the environment set; it never modifies the verifier itself.

Usage:
  python3 tools/run_verify.py --eval-repo /path/to/MUSA_Operator_Compliance --level 2 ...
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VERIFIER = os.path.join(HERE, "verify_candidate.py")


def main() -> int:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--eval-repo", default=os.environ.get("KB_EVAL_REPO"))
    known, rest = ap.parse_known_args()
    repo = os.path.abspath(known.eval_repo) if known.eval_repo else None
    if not repo:
        raise SystemExit("--eval-repo (or KB_EVAL_REPO) is required")
    if not os.path.isfile(os.path.join(repo, "src", "kernelbench", "correctness.py")):
        raise SystemExit(f"invalid evaluation repo (missing src/kernelbench/correctness.py): {repo}")
    if not os.path.isfile(VERIFIER):
        raise SystemExit(f"missing frozen verifier: {VERIFIER}")
    env = dict(os.environ, KB_EVAL_REPO=repo)
    src = os.path.join(repo, "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    os.execvpe(sys.executable, [sys.executable, VERIFIER] + rest, env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
