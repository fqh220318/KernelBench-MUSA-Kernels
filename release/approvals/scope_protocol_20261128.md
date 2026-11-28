# R3-00 scope and protocol freeze

- Date: 2026-11-28
- Maintainer decision (session): keep the candidate-dataset scope and the 604-cell
  matrix; new protocol name `kb-musa-v3`.

## Scope

- Paper type: candidate dataset; no performance, ranking or speedup claims; KB-11
  stays out of scope.
- Objects: 302 (100 L1, 100 L2, 50 L3, 2 repair, 50 library baselines).
- Matrix: 604 cells = 250 task candidates x 2 seeds + 50 library x 2 seeds + 4 parity.
- Environment: FP32, eval mode, official shapes, single MTT S4000; no L4, training,
  dynamic shapes or multi-GPU.

## Protocol

- `kb-musa-v3` replaces `kb-musa-v2` because the runner's raw-dtype gate and the
  formal identity/dependency binding change materially.
- Consequence: **all 604 v2 records are historical only**; every required cell must
  be re-executed under `kb-musa-v3` into a new evidence root and tag. The v2 tag
  `kb-musa-v2-evidence` is retained read-only and is not rewritten.

## Identity model

- Every new record stores the full `evidence_code_commit` that existed when the run
  was executed, plus eval and upstream commits.
- The final release identity is bound by the maintainer's final annotated tag or an
  external release manifest (code tree + evidence index/selection digests); the
  builder does not inject the current HEAD into tracked files.
