"""Audit official references using isolated Torch-MUSA workers."""
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from kernelbench.audit import main

if __name__ == '__main__':
    raise SystemExit(main())
