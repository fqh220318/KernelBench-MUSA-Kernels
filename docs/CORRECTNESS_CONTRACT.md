# Correctness contract (KB-MUSA v3)

The machine-readable contract is `release/correctness_contract.json`
(`kb_musa_correctness_contract/3.0.0`). This page explains it.

## References

- `cpu_fp32`: upstream `Model` executed on CPU in float32 eval mode; counted as a
  candidate pass.
- `musa_upstream_parity`: upstream `Model` executed on the same MUSA device as the
  candidate; only for L3 48/49, reported as `same_device_parity_*`, never counted as a
  CPU-reference candidate pass.

## Gates (all must hold for a pass)

| gate | rule |
|---|---|
| protocol | record `protocol_version == kb-musa-v3` |
| formal | record `formal is true`; diagnostic records cannot enter the release |
| runner/contract | record hashes equal the frozen runner and contract files |
| candidate/problem | SHA-256 equals selected candidate and frozen problem hash |
| evidence code | record `evidence_code_commit` equals the release identity commit |
| eval/upstream | full commit strings equal the identity/spec values |
| device/snapshot | record values equal the release identity |
| raw dtype | **raw output dtypes are compared before any float()/cpu() conversion** |
| structure | output container (tensor/list/tuple), output count and every raw shape match |
| numeric | `allclose` with atol=rtol=1e-2, finite error metrics, zero NaN/Inf |
| tolerance | record tolerance equals the contract, including `contract_sha256` |
| dependencies | the declared dependency closure hashes match the actual files |
| tree | KB and evaluation repositories were clean (`dirty=false`) |

## Tolerance and families

`atol=rtol=1e-2` is a reviewable engineering bound; FP32 CPU/MUSA kernels agree far
better for most tasks (see `verification/numeric_report.json`). The contract maps
problem names to families (convolution, matmul, normalization, softmax/attention,
recurrent, reduction, pooling, elementwise default) with per-family rationale.

Relative error is `max_abs_diff / max(max|ref|, 1e-12)`. Every record also stores a
local diagnostic (`worst_error`): output/flat index, reference/candidate values,
local reference scale, element tolerance and minimum tolerance margin. Large absolute
errors are listed in the numeric report with that margin, so a large global reference
scale cannot hide a locally out-of-tolerance element.

## Change policy

Changing tolerance, reference type, seeds, transform, dtype policy or gates
invalidates affected evidence and requires a protocol bump plus a new evidence cycle.
`candidate_correctness_pass` remains a correctness result, not `ported_verified`.
