# L3 48/49 reference decision (parity-only)

- Date: 2026-11-28
- Protocol: kb-musa-v2 (historical; v3 parity policy in parity_reference_v3_20261128.md)
- Scope: L3 problem 48 (`Mamba2ReturnY`) and 49 (`Mamba2ReturnFinalState`)
- Decision: **parity-only**. The upstream `Model` executed on the same MUSA device is the
  only reference for these two tasks. `same_device_parity_pass` is reported separately and
  is **never** counted as a CPU-reference `candidate_correctness_pass`, and never included
  in the 248-task candidate-pass claim.
- Basis: the models build a random-`A` recurrence, cumsum and exponentiate it; with the
  official shapes the outputs are order 1e20 and the CPU-vs-MUSA comparison is dominated by
  chaotic amplification (documented in `docs/L3_4849_PARITY.md`).
- Approval source: maintainer instruction in the project session on 2026-11-28 selecting
  "parity-only, with an approval record" for the second rework.
- Review status: approved for v2-rc by the maintainer instruction above; any widening of the
  claim (counting parity as candidate pass, or using `musa_upstream` as a formal reference
  for the overall pass count) requires a new explicit approval.
