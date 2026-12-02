# Phase 3: CPU-work observation and full reference audit

## Implementation

The reference auditor now includes a separate untimed diagnostic forward using
TorchDispatchMode, operator backend-registration inspection and log-warning
checks. It records device-to-host tensor copies and CPU tensor arithmetic, and
keeps host scalar synchronization and metadata operations separate.

CPU work observations make a reference diagnostic, with concrete operator
records; they do not turn a task into unsupported by guesswork. A clean trace
means no_observed_cpu_fallback, not proof of no CPU work inside vendor C++ code.

## Validation before launch

- 33 CPU-only tests passed.
- Five target-device controls passed, including an intentionally wrong execution
  path that copies MUSA input to CPU, computes sin and copies back.
- Normal MUSA ReLU/add, matmul and scalar item() controls were not mislabelled.
- Timed forwards do not run under TorchDispatchMode.
- The 250-task source inventory is unchanged.

## Full audit protocol

L1=100, L2=100, L3=50. One fresh process per task, one visible device, two
input seeds, two warmups, five Event samples per seed, 300-second worker timeout.
Each run freezes the auditor's Python source and records its SHA-256 hashes.
Job/result/log and atomically updated manifest files live outside the Git repo.
The primary output directory and launcher PID are recorded in
../results/reference_full_launch.json.

The launch and evolving counts are runtime facts, not static claims in this
file. A complete=true manifest means every selected task produced a status;
it does not mean every task is supported. Errors, unsupported operators,
resource limits and diagnostics are reported separately. No candidate compilation
or speedup experiment is part of this audit.

## Launch verified

Run directory: `../results/reference_full_20261129_210642/`.
Launcher metadata: `../results/reference_full_launch.json`.
The first three L1 tasks completed as supported; the manifest was still
complete=false at this checkpoint. All frozen auditor file hashes matched.
Use `python -B scripts/reference_audit_status.py` for current counts.
