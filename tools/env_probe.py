#!/usr/bin/env python3
"""Probe the actual environment and write release/release_identity.json (KB-MUSA v2)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import strictjson  # noqa: E402


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run(cmd):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout
    except Exception:  # noqa: BLE001
        return ""
    return out


def device_uuid() -> str:
    out = run(["mthreads-gmi", "-q"])
    m = re.search(r"GPU UUID\s*:\s*(\S+)", out)
    return m.group(1) if m else "unknown"


def gmi_version() -> str:
    out = run(["mthreads-gmi"])
    m = re.search(r"mthreads-gmi:(\S+)", out)
    return m.group(1) if m else "unknown"


def driver_version() -> str:
    out = run(["mthreads-gmi"])
    m = re.search(r"Driver Version:(\S+)", out)
    return m.group(1) if m else "unknown"


def device_name() -> str:
    out = run(["mthreads-gmi"])
    m = re.search(r"(MTT\s+S\d+\w*)", out)
    return m.group(1) if m else "unknown"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--eval-repo", required=True)
    ap.add_argument("--upstream-commit", required=True)
    ap.add_argument("--evidence-release", default="kb-musa-v2-evidence")
    ap.add_argument("--out", default=None)
    ap.add_argument("--kb-commit", default=None)
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    eval_repo = os.path.abspath(args.eval_repo)
    import torch  # local import: probe runs on the MUSA host

    try:
        import torchada  # noqa: F401
        torch_musa = getattr(torch, "musa", None)
        torch_musa_version = getattr(torch_musa, "__version__", "unknown") if torch_musa else "unknown"
    except Exception:  # noqa: BLE001
        torch_musa_version = "unknown"
    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_musa": torch_musa_version,
        "driver": driver_version(),
        "mthreads_gmi": gmi_version(),
        "device_name": device_name(),
        "hostname": platform.node(),
    }
    uuid = device_uuid()
    material = {
        "device_uuid": uuid,
        "device_name": env["device_name"],
        "driver": env["driver"],
        "mthreads_gmi": env["mthreads_gmi"],
        "python": env["python"],
        "torch": env["torch"],
        "torch_musa": env["torch_musa"],
    }
    snapshot = "msnap-" + sha256_text(json.dumps(material, sort_keys=True, separators=(",", ":")))[:16]
    kb_commit = args.kb_commit or run(["git", "-C", root, "rev-parse", "HEAD"]).strip()
    eval_commit = run(["git", "-C", eval_repo, "rev-parse", "HEAD"]).strip()
    identity = {
        "schema": "kb_musa_release_identity/2.0.0",
        "protocol_version": "kb-musa-v2",
        "kb_commit": kb_commit,
        "eval_source_commit": eval_commit,
        "upstream_source_commit": args.upstream_commit,
        "evidence_release": args.evidence_release,
        "device_instance_id": "gpu-" + hashlib.sha256(uuid.encode()).hexdigest()[:16] if uuid != "unknown" else "unknown",
        "snapshot_id": snapshot,
        "environment": env,
        "notes": [
            "snapshot_id is derived from device UUID, device name, driver, mthreads-gmi, python, torch and torch_musa",
            "container image digest is not available on this host; see environment.lock.json",
        ],
    }
    out = args.out or os.path.join(root, "release", "release_identity.json")
    strictjson.dump(out, identity)
    print(json.dumps({"device_instance_id": identity["device_instance_id"],
                      "snapshot_id": identity["snapshot_id"], "out": out}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
