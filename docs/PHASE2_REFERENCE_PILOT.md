# Phase 2: isolated reference auditor and six-task hardware pilot

## Implemented

- Explicit Torch-MUSA runtime; no torchada import or CUDA API routing.
- Fresh worker process per task, source hash verification and bounded timeout.
- Cold and post-warmup output structure, raw dtype/shape/device and finite checks.
- Two input seeds, two warmups and five MUSA Event samples per input in this pilot.
- Bounded CPU snapshots for value stability; mixed integer outputs compared exactly.
- Worker environment credential scrubbing, local audit lock and idle-device launch check.
- Atomic manifests, per-task jobs/results/logs and structured failure categories.
- Subsequent audit runs freeze Python auditor sources under auditor_source; that orchestration enhancement passed CPU tests after the initial hardware pilot.

## Validation

- 26 CPU-only tests passed in the CPU environment.
- Six official references passed in the MUSA environment on MTT S4000.
- Runtime: Python 3.10.8, torch 2.2.0, torch_musa 1.3.0+81caf0a; driver 2.7.0.
- All 250 task sources still match their pinned hashes.
- The original source repositories remain clean and unchanged. No candidates were built.

| Task | Reference Event mean (ms) | Cold/post-warmup values compared |
| --- | ---: | --- |
| L1/P1 | 8.479 | yes |
| L1/P20 | 18.060 | skipped: output exceeds snapshot byte budget |
| L1/P47 | 15.816 | yes |
| L1/P51 | 15.338 | yes |
| L2/P12 | 11.694 | yes |
| L3/P1 | 17.956 | yes |

Event values above average ten samples (five per input seed); they are pilot reference timings, not candidate scores or formal speedups.

## Evidence locations

- `../results/reference_pilot_summary.json` contains the summary and manifest SHA-256.
- The manifest path is `/root/autodl-tmp/dyj-musa/results/reference_pilot_20261129_204934/manifest.json`.
- `../results/bootstrap/audit_cpu_tests.log` contains the CPU test results.

## Remaining limits

- Six tasks are audited here; no claim about all 250 references is made.
- Output placement is checked, but internal CPU fallback is not instrumented.
- L1/P20 output exceeds the 64 MiB snapshot budget: metadata/device/finite checks passed, value stability was explicitly skipped.
- The lock coordinates only our audit processes sharing the same cache; it does not reserve the GPU against unrelated users.
- Full-suite audit, baseline publication, candidate compiler/loader and unified correctness/performance evaluator remain next steps.
- Main source inventory remains not_audited; compatibility evidence is scoped to the selected-task run.

Next: add operator-level fallback evidence or an explicit diagnostic policy, then audit all 250 tasks with resource/error statuses reported separately.
