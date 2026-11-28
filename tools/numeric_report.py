#!/usr/bin/env python3
"""Numeric error report generated only from the selected formal runs (KB-MUSA v2)."""
from __future__ import annotations

import argparse
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import strictjson  # noqa: E402


def pct(values, q):
    if not values:
        return None
    values = sorted(values)
    idx = min(len(values) - 1, max(0, int(round(q * (len(values) - 1)))))
    return values[idx]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--evidence-root", required=True)
    ap.add_argument("--selection", default=None)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--md-out", default=None)
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    evidence_root = os.path.abspath(args.evidence_root)
    selection_path = args.selection or os.path.join(evidence_root, "EVIDENCE_SELECTION.json")
    selection = strictjson.load(selection_path)
    records = []
    for e in selection["cells"]:
        rec = strictjson.load(os.path.join(evidence_root, e["record_path"]))
        rec["_cell_id"] = e["cell_id"]
        records.append(rec)
    stats = {}
    large = []
    failed = []
    for level in (1, 2, 3):
        rows = [r for r in records if r["level"] == level]
        vals = [float(r["max_abs_diff"]) for r in rows
                if isinstance(r.get("max_abs_diff"), (int, float)) and math.isfinite(r["max_abs_diff"])]
        stats[level] = {
            "records": len(rows),
            "pass": sum(1 for r in rows if r["result"] == "candidate_correctness_pass"),
            "mismatch": sum(1 for r in rows if r["result"] == "candidate_correctness_mismatch"),
            "parity_pass": sum(1 for r in rows if r["result"] == "same_device_parity_pass"),
            "blocked": sum(1 for r in rows if r["result"] in ("blocked", "unknown", "timeout")),
            "finite_abs": len(vals),
            "p50": pct(vals, 0.5), "p90": pct(vals, 0.9), "p99": pct(vals, 0.99),
            "max": max(vals) if vals else None,
        }
        for r in rows:
            v = r.get("max_abs_diff")
            if isinstance(v, (int, float)) and math.isfinite(v) and v > 1.0:
                large.append({"cell_id": r["_cell_id"], "level": level,
                              "problem_id": r["problem_id"], "result": r["result"],
                              "max_abs_diff": float(v), "relative_error": r.get("relative_error"),
                              "reference_abs_scale": r.get("reference_abs_scale"),
                              "seed": r["seed"]})
            if r["result"] not in ("candidate_correctness_pass", "same_device_parity_pass"):
                failed.append({"cell_id": r["_cell_id"], "result": r["result"],
                               "reason": r.get("reason") or r.get("error_type")})
    large.sort(key=lambda x: x["max_abs_diff"], reverse=True)
    payload = {
        "schema": "kb_musa_numeric_report/3.0.0",
        "protocol_version": "kb-musa-v3",
        "source_run_ids": sorted({e["run_id"] for e in selection["cells"]}),
        "levels": stats,
        "large_abs_errors": large[:100],
        "failed_records": failed,
    }
    json_out = args.json_out or os.path.join(root, "verification", "numeric_report.json")
    md_out = args.md_out or os.path.join(root, "docs", "NUMERIC_ERRORS.md")
    strictjson.dump(json_out, payload)
    lines = ["# Numeric Error Report (KB-MUSA v2)", "",
             "Generated from the selected formal runs only (`EVIDENCE_SELECTION.json`).",
             "Tolerance: atol=rtol=1e-2; relative error = max_abs_diff / max(max|ref|, 1e-12).", "",
             "| level | records | pass | mismatch | parity | blocked | p50 | p90 | p99 | max |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    fmt = lambda v: "null" if v is None else f"{v:.3e}"
    for level, s in stats.items():
        lines.append(f"| {level} | {s['records']} | {s['pass']} | {s['mismatch']} | {s['parity_pass']} | "
                     f"{s['blocked']} | {fmt(s['p50'])} | {fmt(s['p90'])} | {fmt(s['p99'])} | {fmt(s['max'])} |")
    lines += ["", "## Records with |max_abs_diff| > 1.0", "",
              "| cell | result | max_abs | relative | ref scale |", "|---|---|---:|---:|---:|"]
    for r in large[:100]:
        lines.append(f"| {r['cell_id']} | {r['result']} | {r['max_abs_diff']:.3e} | "
                     f"{fmt(r['relative_error'])} | {fmt(r['reference_abs_scale'])} |")
    if not large:
        lines.append("| - | - | - | - | - |")
    lines += ["", "## Failed / blocked records", ""]
    for r in failed[:100]:
        lines.append(f"- `{r['cell_id']}`: {r['result']} ({r['reason']})")
    if not failed:
        lines.append("- none")
    os.makedirs(os.path.dirname(os.path.abspath(md_out)), exist_ok=True)
    with open(md_out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"records={len(records)} large={len(large)} failed={len(failed)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
