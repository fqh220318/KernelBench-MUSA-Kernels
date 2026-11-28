# L3 48/49 parity policy (R3-00/R3-06)

- Date: 2026-11-28
- Maintainer decision (session): keep the **parity-only** policy for L3 48/49.
- 8 cpu_fp32 cells (primary and library, seeds 0 and 1) remain
  `candidate_correctness_mismatch` in the denominator and are explained by the
  documented numerical-instability analysis.
- 4 same-device parity cells (primary and library, seed 0) are reported as
  `same_device_parity_pass` and are never converted into CPU-reference candidate
  passes.
- The v3 approval record must be signed off by the maintainer before R3-10; this
  file records the policy decision, not an agent approval.
