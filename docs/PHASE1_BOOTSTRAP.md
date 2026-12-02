# Phase 1: independent source and environment checkpoint

This phase creates a development baseline without changing the colleague's
repositories, worktrees, environment, evidence, or running processes.

## Imported materials

- `sources/eval-v2`: tracked files from de3c1efa054fdafebeb294c48aff91b4322029d1.
- `sources/KernelBench-MUSA-Kernels`: tracked files from
  e953e07ca7d27d0991c7bc67651dc7496e688a6a.
- The benchmark imports only LICENSE and the 250 Level 1-3 problem sources.
- Each exported file is verified by SHA-256. The workspace-level
  `../doc/source_snapshots.json` records the full export hashes.
- The main repository records source commit/tree identity and each problem's hash.

The old eval-v2 is a worktree sharing the colleague's Git database. The new
exports intentionally contain no `.git` worktree link. The benchmark's `.git`
is its own independent repository.

## Validation boundary

Inventory integrity and software presence are CPU/metadata checks. No model,
MUSA tensor, candidate compilation, or GPU measurement is required here.
The existing 248/250 CPU-reference candidate results are not imported as
Torch-MUSA reference compatibility results. All task statuses are not_audited.

## Next checkpoint

Implement a process-isolated official reference auditor. Start with a small,
representative selection, then audit all 250 tasks using the same worker.
Record raw device/dtype/shape/structure, finite values, cold/post-warmup
behavior, errors/timeouts, runtime versions, and source hashes. Candidate
correctness and speedup work starts after the reference path is reliable.

## Checks completed at this checkpoint

- 250/250 task hashes and level/id coverage verified.
- 1,364/1,364 exported tracked files verified against source snapshots.
- 11 CPU-only tests passed (missing/modified sources, duplicate IDs, path
  traversal, relocation, lazy imports, tool failure/timeout, and report exit status).
- All Python sources parsed with Python 3.10 grammar.
- Environment metadata and compiler/driver version commands passed; no task
  or candidate was compiled or executed.
- Original eval-v2 and candidate repositories remain at their pinned commits
  with clean working trees. No commit or push was performed.

Raw logs are outside the repository at `../results/bootstrap/`. These checks
prove inventory/setup integrity only, not MUSA reference compatibility.
