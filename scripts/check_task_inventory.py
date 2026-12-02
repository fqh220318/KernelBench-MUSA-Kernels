"""Check the 250 pinned sources without importing PyTorch or task modules."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kernelbench.dataset import list_tasks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    tasks = list_tasks(args.root)
    expected = {(level, pid) for level, count in ((1, 100), (2, 100), (3, 50)) for pid in range(1, count + 1)}
    if {(task.level, task.problem_id) for task in tasks} != expected:
        raise ValueError("Task inventory must contain L1=100, L2=100, L3=50")
    print(json.dumps({"source_hashes_verified": len(tasks), "levels": dict(Counter(task.level for task in tasks)), "reference_statuses": dict(Counter(task.reference_status for task in tasks))}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
