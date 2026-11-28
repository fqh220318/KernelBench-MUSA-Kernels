# KernelBench-MUSA-Kernels

MUSA (MTT S4000) candidates for KernelBench L1-L3, with a machine-checkable
correctness-release control plane.

## Current release candidate: v4-rc

- Protocol: `kb-musa-v4`; paper type: `candidate_dataset` (no performance claim).
- KB code commit: `6be75a4e92f00ddca785265e2ee31bb756d3c9fc`; evidence release tag: `kb-musa-v4-evidence (pending)`.
- Evaluation repo commit: `de3c1efa054fdafebeb294c48aff91b4322029d1`; upstream KernelBench commit: `8d037710795d00fb23b58a8d43d033ea8f44038e`.
- Device: `gpu-05dad6a9ba800a3c`; snapshot: `msnap-37044f1ba114b322`.
- Objects: 302 candidate/baseline files (250 primary,
  2 repair, 50 library baselines);
  all 100 `level1/` objects are disclosed as unknown legacy provenance.

> Evidence status: the checked-in matrix/status is `v3-rc`; the v4-rc evidence window is still pending.
> The counts below are the last frozen measurement and must be regenerated after the final evidence run.

| matrix status | cells |
|---|---:|
| required | 604 |
| candidate correctness pass | 592 |
| candidate correctness mismatch | 8 |
| same-device parity pass | 4 |
| blocked / unknown / timeout / missing | 0 |

The matrix is 604 cells: 250 task candidates x 2 seeds,
50 library baselines x 2 seeds, and 4 parity cells for L3 48/49 (seed 0).

Runtime kernel coverage: 139 kernel / 11 port / 0 failed over 150 candidates.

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
