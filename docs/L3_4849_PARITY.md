# L3 48/49 Parity Analysis (Mamba2)

## Why these two tasks are special

The upstream models `48_Mamba2ReturnY` and `49_Mamba2ReturnFinalState` build their
recurrence from random `A` parameters (`torch.randn`), apply `cumsum` over the sequence and
then exponentiate (`exp(segsum(A))`). With the official shapes this produces outputs on the
order of **1e20** for both the CPU reference and the MUSA candidate.

At that magnitude a model of this kind is **chaotic**: tiny differences between CPU math and
MUSA math (different reduction order, different libm) are amplified by the exponential
recurrence until the outputs are no longer element-wise comparable. For this reason the
CPU-reference comparison is not a meaningful correctness signal for these two tasks.

## What is reported instead

- Reference: the **upstream `Model` executed on the same MUSA device** (`musa_upstream`).
- Candidate: the `ModelNew` port executed on the same MUSA device.
- Result type: `same_device_parity_pass` — reported separately, **never** counted as
  `candidate_correctness_pass` and never included in the 250-task pass count.

## Evidence (seed 0, 1, 2)

| arm | problem | seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|
| kernel/port | 48 | parity_pass, max_abs 0.0 | parity_pass, 0.0 | parity_pass, 0.0 |
| kernel/port | 49 | parity_pass, 0.0 | parity_pass, 0.0 | parity_pass, 0.0 |
| library baseline | 48 | parity_pass, 0.0 | parity_pass, 0.0 | parity_pass, 0.0 |
| library baseline | 49 | parity_pass, 0.0 | parity_pass, 0.0 | parity_pass, 0.0 |

Records (private evidence): `evidence/kb_musa_audit/l3_same_device/l3_same_device_{l3,l3_library}_{048,049}[_s1|_s2].json`,
each bound to candidate/problem/runner SHA-256, `device_instance_id=gpu-05dad6a9ba800a3c`,
`snapshot_id=musa-5f9d7b9dd1233a68`, seed, tolerance and timestamps.

## Kernel coverage

Neither task executes a custom kernel: the runtime kernel coverage records them as
`port` (their forward has no Python-level elementwise operator that can be replaced; the
Mamba2 recurrence uses `cumsum`/`einsum`/`exp` on the library path). The parity result is
therefore evidence of **port faithfulness**, not of custom-kernel correctness. They are
labelled `port_same_device` in `level3/arms.json`.

## Decision

- Reference type: `musa_upstream_parity` (approved by the maintainer for v1).
- Count: excluded from the 250/250 candidate-pass claim; reported as parity-only.
- Re-evaluation: if a future release wants these tasks in the pass count, a numerically
  stable reformulation or an approved reference-validity argument is required.
