#!/usr/bin/env python3
"""Numeric error report generated only from the selected formal runs (KB-MUSA v4).

The family of every (level, problem_id) is read from ``release/families.json``.
A missing, duplicate, unknown or out-of-range family position is a hard error:
the report never falls back to a default family.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import strictjson  # noqa: E402

FAMILY_SCHEMA = "kb_musa_families/4.0.0"
FAMILIES = ("convolution", "matmul", "normalization", "softmax_attention",
            "recurrent", "reduction", "pooling", "elementwise")
POSITIONS = ({(1, pid) for pid in range(1, 101)}
             | {(2, pid) for pid in range(1, 101)}
             | {(3, pid) for pid in range(1, 51)})
REPORT_SCHEMA_PREFIX = "kb_musa_numeric_report"
PASS = "candidate_correctness_pass"
PARITY_PASS = "same_device_parity_pass"


def pct(values, q):
    if not values:
        return None
    values = sorted(values)
    idx = min(len(values) - 1, max(0, int(round(q * (len(values) - 1)))))
    return values[idx]


def sha256_file(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def load_family_map(root, protocol):
    """Load and validate release/families.json; return (map, error message)."""
    path = os.path.join(root, "release", "families.json")
    try:
        data = strictjson.load(path)
    except (OSError, ValueError) as exc:
        return None, f"cannot read release/families.json: {exc}"
    if not isinstance(data, dict):
        return None, "release/families.json is not a JSON object"
    if data.get("schema") != FAMILY_SCHEMA:
        return None, (f"families schema {data.get('schema')!r} != {FAMILY_SCHEMA!r}")
    if data.get("protocol_version") != protocol:
        return None, (f"families protocol {data.get('protocol_version')!r} != {protocol!r}")
    entries = data.get("entries")
    if not isinstance(entries, list):
        return None, "families entries must be a JSON array"
    family_map = {}
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or set(entry) != {"level", "problem_id", "family"}:
            return None, (f"families entry {index} must contain exactly "
                          "level/problem_id/family")
        level = entry["level"]
        problem_id = entry["problem_id"]
        family = entry["family"]
        if isinstance(level, bool) or level not in (1, 2, 3):
            return None, f"families entry {index}: invalid level {level!r}"
        limit = 50 if level == 3 else 100
        if (isinstance(problem_id, bool) or not isinstance(problem_id, int)
                or not 1 <= problem_id <= limit):
            return None, (f"families entry {index}: invalid problem_id {problem_id!r} "
                          f"for level {level}")
        if family not in FAMILIES:
            return None, (f"families entry {index}: unknown family {family!r} "
                          f"for {level}/{problem_id}")
        key = (level, problem_id)
        if key in family_map:
            return None, f"duplicate families entry for level/problem {key}"
        family_map[key] = family
    missing = sorted(POSITIONS - set(family_map))
    extra = sorted(set(family_map) - POSITIONS)
    if missing or extra:
        return None, (f"families coverage mismatch: {len(missing)} missing "
                      f"(first: {missing[:3]}), {len(extra)} extra "
                      f"(first: {extra[:3]})")
    return family_map, None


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
    contract_path = os.path.join(root, "release", "correctness_contract.json")
    try:
        contract = strictjson.load(contract_path)
    except (OSError, ValueError) as exc:
        print(f"numeric_report: cannot read release/correctness_contract.json: {exc}",
              file=sys.stderr)
        return 2
    protocol = contract.get("protocol_version")
    if not isinstance(protocol, str) or not protocol.startswith("kb-musa-v"):
        print(f"numeric_report: unsupported contract protocol {protocol!r}", file=sys.stderr)
        return 2
    major = protocol.rsplit("-", 1)[-1].lstrip("v")
    if not major.isdigit():
        print(f"numeric_report: cannot derive report version from {protocol!r}",
              file=sys.stderr)
        return 2
    family_map, family_error = load_family_map(root, protocol)
    if family_error is not None:
        print(f"numeric_report: {family_error}", file=sys.stderr)
        return 2
    contract_sha = sha256_file(contract_path)

    selection_path = args.selection or os.path.join(evidence_root, "EVIDENCE_SELECTION.json")
    try:
        selection = strictjson.load(selection_path)
        records = []
        for entry in selection["cells"]:
            rec = strictjson.load(os.path.join(evidence_root, entry["record_path"]))
            key = (rec.get("level"), rec.get("problem_id"))
            if key not in family_map:
                print(f"numeric_report: record {entry.get('cell_id')!r} has no family "
                      f"for level/problem {key}", file=sys.stderr)
                return 2
            rec["_cell_id"] = entry["cell_id"]
            rec["_family"] = family_map[key]
            records.append(rec)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"numeric_report: cannot read selected evidence: {exc}", file=sys.stderr)
        return 2

    all_families = sorted(set(family_map.values()))
    stats = {}
    family_stats = {}
    large = []
    failed = []
    for level in (1, 2, 3):
        rows = [r for r in records if r["level"] == level]
        vals = [float(r["max_abs_diff"]) for r in rows
                if isinstance(r.get("max_abs_diff"), (int, float))
                and math.isfinite(r["max_abs_diff"])]
        stats[level] = {
            "records": len(rows),
            "pass": sum(1 for r in rows if r["result"] == PASS),
            "mismatch": sum(1 for r in rows if r["result"] == "candidate_correctness_mismatch"),
            "parity_pass": sum(1 for r in rows if r["result"] == PARITY_PASS),
            "blocked": sum(1 for r in rows if r["result"] in ("blocked", "unknown", "timeout")),
            "finite_abs": len(vals),
            "p50": pct(vals, 0.5), "p90": pct(vals, 0.9), "p99": pct(vals, 0.99),
            "max": max(vals) if vals else None,
        }
        fam = {name: {"records": 0, "pass": 0, "mismatch": 0,
                      "parity_pass": 0, "blocked": 0} for name in all_families}
        for r in rows:
            bucket = fam[r["_family"]]
            bucket["records"] += 1
            if r["result"] == PASS:
                bucket["pass"] += 1
            elif r["result"] == "candidate_correctness_mismatch":
                bucket["mismatch"] += 1
            elif r["result"] == PARITY_PASS:
                bucket["parity_pass"] += 1
            else:
                bucket["blocked"] += 1
        family_stats[str(level)] = fam
        for r in rows:
            v = r.get("max_abs_diff")
            if isinstance(v, (int, float)) and math.isfinite(v) and v > 1.0:
                large.append({"cell_id": r["_cell_id"], "level": level,
                              "problem_id": r["problem_id"], "result": r["result"],
                              "family": r["_family"],
                              "max_abs_diff": float(v),
                              "relative_error": r.get("relative_error"),
                              "reference_abs_scale": r.get("reference_abs_scale"),
                              "worst_error": r.get("worst_error"), "seed": r["seed"]})
            if r["result"] not in (PASS, PARITY_PASS):
                failed.append({"cell_id": r["_cell_id"], "result": r["result"],
                               "reason": r.get("reason") or r.get("error_type")})
    large.sort(key=lambda x: x["max_abs_diff"], reverse=True)
    payload = {
        "schema": f"{REPORT_SCHEMA_PREFIX}/{major}.0.0",
        "protocol_version": protocol,
        "source_run_ids": sorted({e["run_id"] for e in selection["cells"]}),
        "levels": stats,
        "families": family_stats,
        "contract_sha256": contract_sha,
        "large_abs_errors": large[:100],
        "failed_records": failed,
    }
    json_out = args.json_out or os.path.join(root, "verification", "numeric_report.json")
    md_out = args.md_out or os.path.join(root, "docs", "NUMERIC_ERRORS.md")
    strictjson.dump(json_out, payload)
    lines = [f"# Numeric Error Report ({protocol})", "",
             "Generated from the selected formal runs only (`EVIDENCE_SELECTION.json`).",
             "Tolerance: atol=rtol=1e-2; relative error = max_abs_diff / max(max|ref|, 1e-12).",
             "Families are read from `release/families.json`; no default fallback.", "",
             "| level | records | pass | mismatch | parity | blocked | p50 | p90 | p99 | max |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    fmt = lambda v: "null" if v is None else f"{v:.3e}"
    for level, s in stats.items():
        lines.append(f"| {level} | {s['records']} | {s['pass']} | {s['mismatch']} | "
                     f"{s['parity_pass']} | {s['blocked']} | {fmt(s['p50'])} | "
                     f"{fmt(s['p90'])} | {fmt(s['p99'])} | {fmt(s['max'])} |")
    lines += ["", "## Records with |max_abs_diff| > 1.0", "",
              "| cell | family | result | max_abs | relative | ref scale | min margin |",
              "|---|---|---|---:|---:|---:|---:|"]
    for r in large[:100]:
        margin = (r.get("worst_error") or {}).get("min_tolerance_margin")
        lines.append(f"| {r['cell_id']} | {r['family']} | {r['result']} | "
                     f"{r['max_abs_diff']:.3e} | {fmt(r['relative_error'])} | "
                     f"{fmt(r['reference_abs_scale'])} | {fmt(margin)} |")
    if not large:
        lines.append("| - | - | - | - | - | - | - |")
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
