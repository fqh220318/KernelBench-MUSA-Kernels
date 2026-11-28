# L3 48/49: same-device parity evidence (v4 policy)

## Why the CPU reference is not used as a correctness target

L3 48 (`Mamba2ReturnY`) and 49 (`Mamba2ReturnFinalState`) build a random `A` matrix,
form `cumsum`, exponentiate and run a long recurrence. With the official shapes the
outputs reach order 1e20. A CPU-reference mismatch is observed, and the difference is
consistent with amplification of round-off; the instability mechanism is **not fully
determined**, and "chaotic" is a working description rather than a proven property.
The same-device upstream model and the candidate agree under the recorded protocol,
so CPU-reference correctness is not claimed either way.

## What is reported

- Primary and library candidates each get 2 seeds of `cpu_fp32` cells in the main
  matrix; these are recorded as `candidate_correctness_mismatch` and stay in the
  denominator.
- 4 parity cells (2 problems x 2 arms, seed 0) use `musa_upstream_parity` and are
  reported as `same_device_parity_pass`; they are never counted as candidate passes.
- Auxiliary seeds 1/2 parity runs are stored in the evidence history, outside the
  formal matrix.

## Stability analysis record

The numeric report keeps the per-cell absolute errors, reference scale and the local
tolerance margin for these cells. The v2/v3 evidence showed absolute differences from
~4.5e13 to ~2.1e16 while the same-device parity result stayed consistent; v3 records
the same diagnostic fields under its protocol. The conclusion is limited to:
same-device upstream and candidate agree under the recorded inputs and tolerances.
This does **not** establish CPU-reference correctness, and it does not prove that the
workload is chaotic.

## Approval

`release/approvals/parity_reference_v3_20261128.md` records the maintainer decision
(parity-only, separate counting); the R4 scope approval
`release/approvals/r4_scope_protocol_20261128.md` keeps that policy for `kb-musa-v4`.
Any widening of the claim requires new approval.
