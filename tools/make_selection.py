#!/usr/bin/env python3
"""Build EVIDENCE_SELECTION.json from completed formal runs (explicit, no latest-wins).

Selection rule: every required cell must have exactly one run record. Duplicate runs
for the same cell are an error; the operator must remove/relocate the unwanted run and
rerun the selection. Run ids are copied into the selection file explicitly.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import strictjson  # noqa: E402
from cellid import cell_id, expand_cells  # noqa: E402


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--evidence-root", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--allow-missing", action="store_true")
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    evidence_root = os.path.abspath(args.evidence_root)
    spec = strictjson.load(os.path.join(root, "release", "release_spec.json"))
    selected = strictjson.load(os.path.join(root, "release", "selected_candidates.json"))
    required = expand_cells(spec, selected)
    required_ids = [c["cell_id"] for c in required]
    by_cell: dict[str, list[dict]] = {}
    for path in sorted(glob.glob(os.path.join(evidence_root, "runs", "*", "record.json"))):
        try:
            rec = strictjson.load(path)
        except Exception as exc:  # noqa: BLE001
            print(f"unreadable record {path}: {exc}", file=sys.stderr)
            return 2
        cid = cell_id(rec["level"], rec["problem_id"], rec["arm"], rec["seed"],
                      rec["input_transform"], rec["reference"])
        if cid not in required_ids:
            continue
        by_cell.setdefault(cid, []).append(rec)
    cells = []
    problems = []
    for cid in required_ids:
        runs = by_cell.get(cid, [])
        if not runs:
            problems.append(f"missing run for {cid}")
            continue
        if len(runs) > 1:
            problems.append(f"ambiguous runs for {cid}: {[r['run_id'] for r in runs]}")
            continue
        rec = runs[0]
        rel = os.path.relpath(os.path.join(evidence_root, "runs", rec["run_id"], "record.json"),
                              evidence_root).replace(os.sep, "/")
        cells.append({"cell_id": cid, "run_id": rec["run_id"],
                      "record_sha256": sha256_file(os.path.join(evidence_root, rel)),
                      "record_path": rel})
    out = args.out or os.path.join(evidence_root, "EVIDENCE_SELECTION.json")
    strictjson.dump(out, {"schema": "kb_musa_evidence_selection/3.0.0",
                          "protocol_version": "kb-musa-v3", "cells": cells})
    print(f"selected={len(cells)} required={len(required_ids)} problems={len(problems)}")
    if problems:
        for p in problems[:10]:
            print(p, file=sys.stderr)
        if not args.allow_missing:
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
