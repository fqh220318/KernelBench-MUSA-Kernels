#!/usr/bin/env python3
"""Update level3/arms.json from runtime kernel coverage (KB-09)."""
from __future__ import annotations

import json
import os

ROOT = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))


def main() -> int:
    cov = json.load(open(os.path.join(ROOT, "verification", "kernel_coverage.json"), encoding="utf-8"))
    by_pid = {}
    for row in cov.get("candidates", []):
        if row.get("level") == 3 and row.get("arm") == "primary":
            key = int(row["path"].split("problem_")[1][:3])
            by_pid[key] = row.get("runtime_arm", "port")
    path = os.path.join(ROOT, "level3", "arms.json")
    arms = json.load(open(path, encoding="utf-8"))
    counts = {}
    for pid, entry in arms.get("problems", {}).items():
        runtime_arm = by_pid.get(int(pid), "port")
        arm = "port_same_device" if int(pid) in (48, 49) else runtime_arm
        entry["runtime_arm"] = runtime_arm
        entry["arm"] = arm
        counts[arm] = counts.get(arm, 0) + 1
    arms["counts"] = counts
    arms["coverage_source"] = "verification/kernel_coverage.json"
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(arms, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    print(json.dumps(counts, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
