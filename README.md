# KernelBench-MUSA

Independent development of a KernelBench benchmark for Moore Threads MUSA.
The repository contains the pinned Level 1-3 task inventory, source provenance,
an environment preflight, and a process-isolated Torch-MUSA reference auditor.
A CUDA-like single-candidate submission API and isolated compiler/evaluator are
implemented; candidate coverage and performance characterization remain in progress.

## Scope and boundaries

- Preserve the 250 original task files (100 L1, 100 L2, 50 L3) byte for byte.
- Measure future candidates against the official Model running on Torch-MUSA.
- Keep candidate generation, prompts, scaffolds, and search outside the benchmark.
- Keep the colleague's 77-package suite and private assets outside this checkout.
- Treat the existing MUSA candidate collection as regression material, not as
  the task definition or the Torch-MUSA performance baseline.

## Current checks

Activate the existing vendor-matched MUSA environment. Do not install a generic
PyTorch wheel over that environment. The inventory check uses only the Python
standard library; environment inspection reads package metadata and compiler /
driver version output, without loading PyTorch or executing task kernels.

```bash
python scripts/check_task_inventory.py
python scripts/inspect_musa_environment.py --output ../results/bootstrap/environment.json
PYTHONPATH=src python -B -m unittest discover -s tests -v
```

`preflight_ok` means the expected software components and tools were found.
It does not mean a GPU kernel ran, a reference is supported, or a candidate is
correct. The source inventory keeps its `reference_status` field at
`not_audited`; use the completed audit manifest as the authority for current
reference status.

## Development sequence

1. Pin source snapshots and record the working environment (this checkpoint).
2. Audit official references in isolated MUSA workers and publish explicit statuses.
3. Implement a candidate ModelNew + MUSA C++ extension submission/evaluation API (initial single-candidate path implemented).
4. Gate Event timing on complete correctness and execution-integrity checks (implemented).
5. Expand hardware validation across representative candidates and document limitations (in progress).

MUSA follows a CUDA-like extension path. The v1 builder uses the installed
Torch-MUSA extension toolchain; it does not require Ascend-specific operator
specs, tiling declarations, or private OPP installation.

## Candidate submission and evaluation

A candidate is one Python file containing `ModelNew`, two literal source strings,
and its exported function list:

- `MUSA_CPP_SRC`: C++ host wrapper and `PYBIND11_MODULE(TORCH_EXTENSION_NAME, ...)` registrations.
- `MUSA_DEVICE_SRC`: MUSA device kernel and host launch wrapper.
- `MUSA_FUNCTIONS`: registered names called from `ModelNew.forward` using the evaluator-injected `MUSA_EXTENSION` proxy.

The builder compiles `.cpp` and `.mu` sources with
`torch_musa.utils.musa_extension.MUSAExtension` into a content-addressed cache.
It does not install into a system-wide location. Build keys include source hashes,
compile flags, Python/Torch/Torch-MUSA, `mcc`, device name, and architecture.
Per-key locks protect concurrent builds, and compiler output is retained.
Compiler and evaluation workers receive an environment with credential-like
variables removed. Candidate Python and native extensions are not sandboxed, so
run untrusted candidates only on an appropriately isolated host.

The evaluator requires a complete reference-audit manifest whose matching task
is `supported` and has no observed CPU fallback. It validates the pinned source
hash, then checks cold and post-warmup output, input immutability, full nested
output structure, shape, dtype, device, tolerance, finite values, and actual
custom-extension calls. It compares the complete output tree, so partial
computation cannot pass. Reference and candidate Event timing alternates order.
Speedup is emitted only if every selected trial is correct and the extension was
called; a correct but slower candidate is reported below 1x. With
`--boundary-cases`, registered small edge inputs are checked before official
performance trials. Boundary checks cover finite extremes and, where relevant,
NaN/Inf classification; they never enter the speedup sample set. The initial
profiles cover L1/P19 and L2/P12. Requesting a profile for an unregistered task
fails explicitly rather than silently reporting zero boundary coverage.

Example (use a new output directory for every run):

```bash
PYTHONPATH=src python -B scripts/evaluate_musa_candidate.py --task 1:19 --candidate examples/candidates/l1_p19_relu.py --reference-audit-manifest ../results/reference_full_20261129_210642/manifest.json --output-dir ../results/candidate-runs/l1p19-relu-run-001 --cache-root ../cache/musa-extensions --input-trials 2 --warmup 2 --repeats 5 \
  --boundary-cases
```

Each run stores the candidate and reference snapshots, job and result JSON,
built `.so`, compile log, and worker log. See
[Candidate evaluation API v1](docs/CANDIDATE_EVALUATION.md) for the full
contract and the first S4000 smoke result. A raw LLM-to-benchmark smoke across L1 and L2 is recorded in
[the bridge report](docs/LLM_BENCHMARK_BRIDGE_SMOKE_2026-11-30.md).

## Source provenance

See `docs/sources.json` for fixed source commits and
`docs/task_manifest.json` for all 250 task SHA-256 hashes. The independent
exports live in the sibling `../sources/` directory and have no shared Git
metadata with the colleague's repositories. See `THIRD_PARTY_NOTICES.md` for
attribution. This checkpoint carries no remote, release tag, or performance claim.

## Reference auditor

See [docs/REFERENCE_AUDIT.md](docs/REFERENCE_AUDIT.md) for the isolated
Torch-MUSA worker, pilot command, status categories and limitations. Output
device checks and dispatcher-visible CPU-work tracing are implemented; native
backend internals are not proven CPU-free.

The first hardware pilot passed 6/6 selected references across Levels 1-3.
See [docs/PHASE2_REFERENCE_PILOT.md](docs/PHASE2_REFERENCE_PILOT.md) for the
actual scope, reference timings, explicit snapshot skip and fallback limitation.
This does not establish compatibility for the remaining 244 tasks.

The 250-task reference audit was run as a separate, frozen-source run. Its
manifest can be inspected without initializing the GPU:

```bash
python -B scripts/reference_audit_status.py
```

See docs/PHASE3_FALLBACK_AND_FULL_AUDIT.md for the protocol. Only the run's
complete flag and per-task records determine completion and compatibility;
launching an audit is not a 250-task support claim.

The complete reference audit finished on the pinned task inventory: 241/250
official Torch-MUSA references executed (L1 100/100, L2 92/100, L3 49/50).
Nine tasks fail at missing MUSA operator dispatch. Large outputs explicitly skip
cold/post-warmup value snapshots above the 64 MiB cap, so this result establishes
reference execution coverage with bounded numerical-repeatability checks, not
candidate correctness or speedup. See [the full audit report](docs/PHASE3_FULL_REFERENCE_AUDIT.md).

## Contributor attribution

Original KernelBench-MUSA implementation: yijiaduan116@gmail.com.

This import contains the KernelBench-MUSA source tree. The sibling ../sources, ../results, and ../cache directories mentioned above remain external workspace artifacts and are not included in this Git repository. Recorded audit outcomes require their original evidence or a fresh run.
