# L3 48/49: parity-only evidence (v3)

## Why the CPU reference is not used

L3 48 (`Mamba2ReturnY`) and 49 (`Mamba2ReturnFinalState`) build a random `A` matrix,
form `cumsum`, exponentiate and run a long recurrence. With the official shapes the
outputs reach order 1e20, and the CPU-vs-MUSA difference is dominated by chaotic
amplification of round-off: the same-device upstream model and the candidate agree
while a CPU reference is not a meaningful correctness target.

## What is reported

- Primary and library candidates each get 2 seeds of `cpu_fp32` cells in the main
  matrix; these are expected `candidate_correctness_mismatch` and stay in the
  denominator.
- 4 parity cells (2 problems x 2 arms, seed 0) use `musa_upstream_parity` and are
  reported as `same_device_parity_pass`; they are never counted as candidate passes.
- Auxiliary seeds 1/2 parity runs are stored in the evidence history, outside the
  formal matrix.

## Stability analysis record

The numeric report keeps the per-cell absolute errors, reference scale and the local
tolerance margin for these cells. The v2 evidence already showed absolute differences
from ~4.5e13 to ~2.1e16 with the same parity result; v3 records the same diagnostic
fields under the new protocol. The conclusion is limited to: same-device upstream and
candidate agree under the recorded inputs and tolerances; this does not establish
CPU-reference correctness.

## Approval

`release/approvals/parity_reference_v3_20261128.md` records the maintainer decision
(parity-only, separate counting). Any widening of the claim requires new approval.
