# Official Torch-MUSA reference audit

The auditor executes the original Model with original initialization and input
constructors. It does not use a handwritten candidate, a library candidate, or
CPU-reference pass records as the MUSA baseline. No shape/dtype/algorithm edits
are made to the official sources. torch_musa is imported directly; torchada is
not imported or used to patch CUDA APIs by this auditor.

## Running a pilot

Activate the vendor-matched MUSA Python environment. Select explicit task IDs
as LEVEL:PROBLEM, and write to a new output directory on the data disk:

```bash
python -B scripts/audit_musa_references.py \
  --tasks 1:1 1:20 1:47 1:51 2:12 3:1 \
  --output-dir ../results/reference-pilot-NEW \
  --cache-root ../cache/reference-audit \
  --input-trials 2 --warmup 2 --repeats 5 --timeout 180
```

The same worker can audit all 250 tasks by omitting --tasks, or select levels
with --levels. Do not start a full audit until the pilot has been reviewed.
Only one worker runs at a time. A cache-local flock prevents two of our audits
sharing the same lock. At launch the GPU must report no running processes.
This local lock is not a reservation against unrelated users; coordinate the
hardware window separately. No old process is stopped or displaced.

## Worker checks

1. Verify task source SHA-256 before importing it in a fresh subprocess.
2. Initialize Torch-MUSA, use visible logical musa:0, and record runtime versions.
3. Construct Model in eval mode and move inputs, parameters and buffers to MUSA.
4. Execute cold; validate output tree, raw dtype/shape/device and finite values.
5. Warm up and repeat validation. Require cold/post-warmup metadata agreement.
6. Compare cold/post-warmup values when output bytes are within the snapshot
   budget (64 MiB by default); compare integers and bool exactly by output.
7. Generate two independent input seeds by default and record event samples for
   each. Report first-call host latency separately from MUSA Event samples.

Large outputs are not cloned on the device for an extra stability check.
Snapshots are copied to CPU only within the configured byte budget; exceeding
it produces an explicit value_stability.checked=false with a reason. Finite
checking is chunked, including strided tensors, to bound temporary allocations.
Same-input repeat tolerances are explicit in each record and do not define
future candidate-correctness tolerances.

## Outputs and failure categories

Each task directory contains job.json, result.json, and full worker.log.
manifest.json is atomically checkpointed after each task, records selected task
IDs, source and auditor hashes, execution settings and device/driver metadata,
and has complete=true only once all selected tasks have returned a status.
An already existing output directory is rejected; no previous run is overwritten.

- supported: official reference executed and passed the stated checks.
- unsupported: runtime reported an unavailable operator/dtype implementation.
- resource_error: timeout or out-of-memory; not proof of semantic incompatibility.
- environment_error: missing runtime, dependency, or initialization failure.
- diagnostic: output contract or cold/warm stability problem.
- runtime_error: other execution exception or worker crash.

Worker failures do not stop subsequent task workers. Timeout kills the process
group. Workers receive no API keys, tokens, passwords, or env-file pointers.
Logs and cache stay within the new project workspace.

## CPU-work observation and interpretation limits

Each input trial has one additional diagnostic forward under TorchDispatchMode.
It records operators and their input/output devices, CPU tensor arithmetic,
MUSA-to-CPU tensor transfers, scalar host synchronization, CPU tensor creation,
and explicit backend CPU-fallback registrations. Pure view/metadata operations
and scalar synchronization are not labelled tensor-compute fallback. Worker logs
are also scanned for native CPU fallback warnings. Measured forwards do not run
under this observer and profiler overhead is not included in Event timing.

Observed CPU tensor compute, device-to-host tensor copies, or CPU fallback
warnings are diagnostic results, not accepted supported baselines. Each record
retains the operator evidence so a human can distinguish deliberate mixed CPU
semantics from a backend fallback; observed CPU work is not automatically called
an unsupported operator.

No observations is reported as no_observed_cpu_fallback. A backend C++ kernel
may do CPU work internally without redispatching visible operators. Consequently
native_backend_internals_verified remains false: this observer does not prove
that every instruction executed on MUSA. CPU dispatch events alone also do not
prove CPU tensor computation; normal MUSA calls require host scheduling.

Event samples here describe the reference audit only. They are not speedups,
formal candidate scores, or evidence that a candidate compiled. The initial
source inventory keeps all 250 tasks at not_audited; audit runs have their own
explicit selected-task denominators. CPU tests use an injected test runtime and
are labelled cpu_test_only; the public CLI always initializes a real MUSA runtime.

## Calibration before the 250-task audit

33 CPU-only tests passed. Five hardware controls passed on MTT S4000: pure
MUSA elementwise, pure MUSA matmul, intentional CPU roundtrip detection, CPU
arithmetic detection, and no false tensor-fallback label for scalar item().
Raw calibration evidence is in ../results/bootstrap/fallback_hardware_controls.json.
