#!/usr/bin/env python3
"""Convenience launcher: run the frozen v2 verifier with KB_EVAL_REPO set.

The official entry point is tools/verify_candidate.py (it accepts --eval-repo itself);
this launcher exists for callers that prefer an env-driven invocation.
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> int:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--eval-repo", default=os.environ.get("KB_EVAL_REPO"))
    known, rest = ap.parse_known_args()
    repo = os.path.abspath(known.eval_repo) if known.eval_repo else None
    if not repo:
        raise SystemExit("--eval-repo (or KB_EVAL_REPO) is required")
    if not os.path.isfile(os.path.join(repo, "src", "kernelbench", "correctness.py")):
        raise SystemExit(f"invalid evaluation repo: {repo}")
    env = dict(os.environ, KB_EVAL_REPO=repo)
    src = os.path.join(repo, "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    os.execvpe(sys.executable, [sys.executable, os.path.join(HERE, "verify_candidate.py")] + rest, env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
