# Correctness contract (KB-MUSA v2)

The machine-readable contract is `release/correctness_contract.json`
(`kb_musa_correctness_contract/2.0.0`). This page explains it.

## References

- `cpu_fp32`: upstream `Model` executed on CPU in float32 eval mode. Counted as a
  candidate pass.
- `musa_upstream_parity`: upstream `Model` executed on the same MUSA device as the
  candidate. Used only for L3 48/49; reported as `same_device_parity_*` and never
  counted as a `candidate_correctness_pass` (approval:
  `release/approvals/parity_reference_20261128.md`).

## Gates (all must hold for a pass)

| gate | rule |
|---|---|
| protocol | record `protocol_version == kb-musa-v2` |
| runner | record `runner_sha256` equals the frozen runner file |
| contract | record `contract_sha256` equals the contract file |
| candidate | record candidate SHA-256 equals the selected candidate |
| problem | record problem SHA-256 equals `release/problem_hashes.json` |
| device/snapshot | record values equal `release/release_identity.json` |
| dtype | candidate and reference dtypes match exactly |
| shape | output count and every output shape match |
| numeric | `allclose` with atol=rtol=1e-2 and finite error metrics |
| tree | KB and evaluation repositories were clean (`dirty=false`) |

## Tolerance rationale

The matrix uses `atol=1e-2, rtol=1e-2`. It is a reviewable engineering bound, not a
claim that every op needs 1e-2: FP32 CPU/MUSA kernels agree far better for most
tasks (see `verification/numeric_report.json`, p50 ~1e-6). The bound covers
order-of-accumulation differences in reductions/GEMM/convolution/normalization and
library `libm` differences, while still rejecting semantic errors. Absolute errors
above 1.0 are listed per record and reviewed (L1-4, L2-65, L3 48/49).

Relative error is defined as `max_abs_diff / max(max|ref|, 1e-12)`; the reference
scale is recorded in every record so zero/near-zero outputs are not hidden.

## Change policy

Changing tolerance, reference type, seeds, transform, dtype policy or gates
invalidates affected evidence and requires a protocol bump plus a new evidence
cycle. `candidate_correctness_pass` remains a correctness result, not
`ported_verified`.
