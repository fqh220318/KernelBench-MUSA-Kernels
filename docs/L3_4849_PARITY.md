# L3 48/49: parity-only evidence (v2)

## Why the CPU reference is not used

L3 48 (`Mamba2ReturnY`) and 49 (`Mamba2ReturnFinalState`) build a random `A` matrix,
form `cumsum`, exponentiate and run a long recurrence. With the official shapes the
outputs reach order 1e20, and the CPU-vs-MUSA difference is dominated by chaotic
amplification of round-off: the same-device upstream model and the candidate agree
exactly enough for parity, while a CPU reference is not a meaningful correctness
target.

## What is reported

- Primary and library candidates each get 2 seeds of `cpu_fp32` cells in the main
  matrix; these are expected `candidate_correctness_mismatch` and are counted as
  such (they are not hidden or removed from the denominator).
- 4 parity cells (2 problems x 2 arms, seed 0) use `musa_upstream_parity` and are
  reported as `same_device_parity_pass`; they are **never** counted as candidate
  passes.
- Auxiliary seeds 1/2 parity runs are stored in the evidence history, outside the
  formal matrix.

## Approval

`release/approvals/parity_reference_20261128.md` records the maintainer decision
(parity-only, separate counting). Any widening of the claim requires new approval.
