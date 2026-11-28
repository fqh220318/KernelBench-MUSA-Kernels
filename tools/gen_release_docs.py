#!/usr/bin/env python3
"""Regenerate README.md and dataset_card.md from the machine-generated status."""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import strictjson  # noqa: E402


def release_label(spec, status):
    """Prefer the final status label; otherwise derive it from the frozen protocol."""
    protocol = str(spec.get("protocol_version") or "")
    major = protocol.rsplit("-", 1)[-1].lstrip("v")
    derived = f"v{major}-rc" if major else "v4-rc"
    current = status.get("release")
    return current if current == derived else derived


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--release-label", default=None,
                    help="override the release label; by default use status, else derive from protocol")
    args = ap.parse_args()
    root = os.path.abspath(args.root)

    def load(rel):
        return strictjson.load(os.path.join(root, rel))

    spec = load("release/release_spec.json")
    identity = load("release/release_identity.json")
    status = load("verification/status.json")
    manifest = load("MANIFEST.json")
    counts = status["counts"]
    total = counts["cells"]
    pass_c = counts["candidate_correctness_pass"]
    mismatch = counts["candidate_correctness_mismatch"]
    parity = counts["same_device_parity_pass"]
    blocked = counts["blocked"] + counts["unknown"] + counts["timeout"] + counts["missing"]
    coverage = None
    cov_path = os.path.join(root, "verification", "kernel_coverage.json")
    if os.path.isfile(cov_path):
        coverage = load("verification/kernel_coverage.json")["counts"]
    cov_line = ("Runtime kernel coverage: {kernel} kernel / {port} port / {failed} failed "
                "over {total} candidates.").format(**(coverage or {"kernel": "?", "port": "?",
                                                                  "failed": "?", "total": "?"}))
    label = args.release_label or release_label(spec, status)
    status_stale = status.get("release") != label
    identity_stale = identity.get("protocol_version") != spec.get("protocol_version")
    stale = status_stale or identity_stale
    status_note = ""
    card_status_note = ""
    if status_stale:
        reason = (f"the checked-in matrix/status is `{status.get('release')}`; "
                  f"the {label} evidence window is still pending.")
    else:
        reason = (f"the checked-in release identity is still "
                  f"`{identity.get('protocol_version')}`; the {label} identity is pending.")
    if stale:
        status_note = (
            f"\n> Evidence status: {reason}\n"
            "> The counts below are the last frozen measurement and must be regenerated "
            "after the final evidence run.\n")
        card_status_note = (
            f"\n> Evidence status: {reason}\n"
            "> The counts above are the last frozen measurement and must be regenerated "
            "after the final evidence run.\n")
    evidence_tag = identity["evidence_release"]
    if stale and spec.get("identity", {}).get("evidence_release"):
        evidence_tag = spec["identity"]["evidence_release"] + " (pending)"
    header = f"""# KernelBench-MUSA-Kernels

MUSA (MTT S4000) candidates for KernelBench L1-L3, with a machine-checkable
correctness-release control plane.

## Current release candidate: {label}

- Protocol: `{spec['protocol_version']}`; paper type: `{spec['paper_type']}` (no performance claim).
- KB code commit: `{identity['kb_commit']}`; evidence release tag: `{evidence_tag}`.
- Evaluation repo commit: `{identity['eval_source_commit']}`; upstream KernelBench commit: `{identity['upstream_source_commit']}`.
- Device: `{identity['device_instance_id']}`; snapshot: `{identity['snapshot_id']}`.
- Objects: {manifest['counts']['objects']} candidate/baseline files ({manifest['counts']['primary_candidate']} primary,
  {manifest['counts']['repair_candidate']} repair, {manifest['counts']['library_baseline']} library baselines);
  all 100 `level1/` objects are disclosed as unknown legacy provenance.
{status_note}
| matrix status | cells |
|---|---:|
| required | {total} |
| candidate correctness pass | {pass_c} |
| candidate correctness mismatch | {mismatch} |
| same-device parity pass | {parity} |
| blocked / unknown / timeout / missing | {blocked} |

The matrix is {spec['matrix']['expected_cells']} cells: 250 task candidates x 2 seeds,
50 library baselines x 2 seeds, and 4 parity cells for L3 48/49 (seed 0).

{cov_line}

## What is verified

- Every cell is bound to one explicit `run_id` in the evidence selection table, and to
  candidate/problem/runner/contract/dependency hashes, device and snapshot.
- CPU-reference passes require dtype, shape, output-count and numeric gates.
- L3 48/49 are **parity-only**: `same_device_parity_pass` is reported separately and is
  never counted as a candidate pass.
- The builder has no latest-wins rule; the validator is fail-closed, checks every
  formal object, and is exercised by a complete valid fixture plus 30+ invalid fixtures.

## Commands

```bash
python -m unittest discover -s tests -p "test_*.py" -v
python tools/audit_products.py --root . --out verification/static_audit.json
python tools/build_manifest.py --root . --evidence-root <private-evidence> --check
python tools/validate_release.py --root . --evidence-root <private-evidence>
python tools/numeric_report.py --root . --evidence-root <private-evidence>
```

## What this is not

- Not `ported_verified`; candidate passes are correctness results under the frozen contract.
- No performance, ranking or speedup claims (KB-11 out of scope).
- Coverage: FP32, eval mode, official shapes, single MTT S4000; not training, dynamic
  shapes, multi-GPU or Level 4.
- All 100 `level1/` objects are unknown (legacy) provenance; the two repair candidates
  are hand-written with unknown prior source. L1 legacy guards (68 without launch
  checks, 18 without dtype guards) are disclosed.
- Heavy ops may dispatch to the shared library; runtime kernel coverage is reported
  separately.

## Layout

```text
level1/ level2/ level3/     candidate kernels (ModelNew)
solutions/level1/           L1 27/33 repairs
solutions/l3_library/       L3 library baselines
release/                    spec, contract, identity, selection, provenance, approvals
verification/               matrix, status, numeric report, audit, coverage
schemas/ tools/ tests/      control plane and tests
docs/                       contract, evidence, reproduce, numeric, provenance, history
```

## License

MIT for this repository; third-party components are listed in `THIRD_PARTY_NOTICES.md`.
"""
    with open(os.path.join(root, "README.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(header)

    card = f"""# Dataset Card: KernelBench-MUSA ({label})

## Dataset description

FP32, eval-mode MUSA implementations for KernelBench L1-L3 tasks, plus library
baselines and repair candidates. Each file is a `ModelNew` that must reproduce the
upstream task semantics.

- Protocol: `{spec['protocol_version']}`
- Objects: {manifest['counts']['objects']} files ({manifest['counts']['primary_candidate']} primary,
  {manifest['counts']['repair_candidate']} repair, {manifest['counts']['library_baseline']} library)
- Verification matrix: {total} cells; {pass_c} candidate passes, {mismatch} mismatches,
  {parity} same-device parity passes, {blocked} blocked/missing.
- Device: MTT S4000, device `{identity['device_instance_id']}`, snapshot `{identity['snapshot_id']}`.
{card_status_note}
## Sources and provenance

See `docs/PROVENANCE.md` and `release/provenance.json`. Upstream KernelBench commit
`{identity['upstream_source_commit']}`; generated files record the generator and commit.

## Uses

Intended for correctness-controlled MUSA kernel research and reproducibility checks of
this release. Not intended for performance comparisons or as evidence of `ported_verified`.

## Limitations

- L3 48/49 are parity-only: CPU-reference mismatch was observed, the same-device
  upstream and candidate agree, and the instability mechanism is not fully determined
  (see `docs/L3_4849_PARITY.md`).
- All 100 `level1/` objects have unknown legacy provenance; the two L1 repair files
  (problems 27/33) are separately hand-written with unknown prior source.
- L1 legacy guards are incomplete and disclosed.
- No non-FP32, training, dynamic-shape, multi-GPU or Level 4 coverage.
- Hidden inputs and private evidence are not part of this dataset.

## Maintenance

The private evidence release is tagged `{evidence_tag}` in
`fqh220318/MUSA_Operator_Compliance_Private_2026`; public code and schemas are in this repository.
"""
    with open(os.path.join(root, "dataset_card.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(card)
    print(f"README.md and dataset_card.md regenerated for {label}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
