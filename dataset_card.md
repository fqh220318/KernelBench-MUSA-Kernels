# Dataset Card: KernelBench-MUSA (v4-rc)

## Dataset description

FP32, eval-mode MUSA implementations for KernelBench L1-L3 tasks, plus library
baselines and repair candidates. Each file is a `ModelNew` that must reproduce the
upstream task semantics.

- Protocol: `kb-musa-v4`
- Objects: 302 files (250 primary,
  2 repair, 50 library)
- Verification matrix: 604 cells; 592 candidate passes, 8 mismatches,
  4 same-device parity passes, 0 blocked/missing.
- Device: MTT S4000, device `gpu-05dad6a9ba800a3c`, snapshot `msnap-37044f1ba114b322`.

> Evidence status: the checked-in matrix/status is `v3-rc`; the v4-rc evidence window is still pending.
> The counts above are the last frozen measurement and must be regenerated after the final evidence run.

## Sources and provenance

See `docs/PROVENANCE.md` and `release/provenance.json`. Upstream KernelBench commit
`8d037710795d00fb23b58a8d43d033ea8f44038e`; generated files record the generator and commit.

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

The private evidence release is tagged `kb-musa-v4-evidence (pending)` in
`fqh220318/MUSA_Operator_Compliance_Private_2026`; public code and schemas are in this repository.
