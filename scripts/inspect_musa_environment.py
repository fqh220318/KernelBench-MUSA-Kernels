"""Inspect software and driver metadata without executing task or candidate code."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kernelbench.environment import main

if __name__ == "__main__":
    raise SystemExit(main())
