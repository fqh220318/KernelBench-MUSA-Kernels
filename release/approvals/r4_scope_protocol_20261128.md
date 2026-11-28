# R4-00 scope, protocol and integer policy freeze

- Date: 2026-11-28
- Baseline: `rework/formal-v3 @ 56638ec`; v3 evidence `f94c2f7` / tag `kb-musa-v3-evidence`.
- Maintainer decisions (session): protocol **`kb-musa-v4`**; keep the 604-cell scope
  (250 tasks x 2 seeds + 50 library x 2 seeds + 4 parity); **integer/index outputs are
  part of the contract and must be compared exactly**; float outputs use the frozen
  atol/rtol policy. Integer *inputs* to kernels remain unsupported.

## Invalidation

The runner comparison and result semantics change materially, so **all 604 v3 records
are historical only**; every required cell is re-executed under `kb-musa-v4` into a new
evidence root (`kb-musa-v4`) and a new tag. v1/v2/v3 evidence tags are read-only and are
not rewritten.

## Raw evidence

Every formal run keeps `record.json`, `.child.json`, `.child.out` and `.child.err`
(empty files are kept as 0-byte files) and every batch keeps its command, cwd,
environment id, batch id, run-id list, child exit codes, stdout/stderr, GPU/process/Git
snapshots. Missing, empty, mis-mapped or post-edited logs make the evidence incomplete.
v3 batch logs do not exist; they are labelled historical-incomplete and are not
fabricated.

## Result semantics

`kind` + `reference` + raw output metadata + contract determine the only legal result:
parity can only produce `same_device_parity_*`; a candidate cell can only pass when all
candidate gates hold; parity is never counted as a candidate pass.
