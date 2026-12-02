"""Read package metadata and compiler/driver versions without loading models."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def _version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _command(command: list[str]) -> dict:
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=15)
        return {
            "command": command,
            "returncode": completed.returncode,
            "output": (completed.stdout + completed.stderr).strip()[:6000],
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"command": command, "returncode": None, "error": str(exc)}


def inspect_environment() -> dict:
    """Collect software metadata; do not import torch or launch a GPU kernel.

    Driver/toolchain presence is distinct from runtime/reference validation.
    Installed distribution versions can differ from runtime __version__ labels.
    """
    musa_home = Path(os.environ.get("MUSA_HOME", "/usr/local/musa"))
    mcc = musa_home / "bin/mcc"
    compiler = str(mcc) if mcc.is_file() else shutil.which("mcc")
    gmi = shutil.which("mthreads-gmi")
    packages = {name: _version(name) for name in ("torch", "torch_musa", "torchvision", "torchada", "einops")}
    checks = {
        "linux": platform.system() == "Linux",
        "python_3_10": sys.version_info[:2] == (3, 10),
        "torch_installed": packages["torch"] is not None,
        "torch_musa_installed": packages["torch_musa"] is not None,
        "einops_installed": packages["einops"] is not None,
        "compiler_found": compiler is not None,
        "driver_tool_found": gmi is not None,
    }
    commands = {}
    if compiler:
        commands["compiler"] = _command([compiler, "--version"])
        checks["compiler_responds"] = commands["compiler"]["returncode"] == 0
    if gmi:
        commands["driver"] = _command([gmi])
        checks["driver_tool_responds"] = commands["driver"]["returncode"] == 0
    return {
        "schema_version": 1,
        "evidence_level": "environment_metadata_only",
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "hostname": platform.node(),
        "musa_home": str(musa_home.resolve()),
        "distribution_versions": packages,
        "commands": commands,
        "checks": checks,
        "preflight_ok": all(checks.values()),
        "runtime_validated": False,
        "reference_tasks_audited": 0,
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    result = inspect_environment()
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0 if result["preflight_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
