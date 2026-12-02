# Candidate submission and evaluation API v1

Date: 2026-11-30  
Target: MTT S4000 (`mp_22`), Torch 2.2.0, torch_musa 1.3.0+81caf0a  
Checkout: `/root/autodl-tmp/dyj-musa/KernelBench-MUSA`

## Scope

This change implements the first CUDA-like single-candidate path for
KernelBench-MUSA. A candidate submits one Python file containing its `ModelNew`,
C++ binding source, MUSA device/launch source, and exported function names. The
benchmark validates the submission contract, compiles and caches a local
extension, dynamically loads it in an isolated worker, compares it with the
pinned official Torch-MUSA reference, and measures MUSA Event latency only after
correctness passes.

No Ascend-specific spec, tiling DSL, OPP registration, or system-wide install
was added. The 9 reference tasks previously classified unsupported remain
excluded from scored candidate runs. This implementation does not claim that
all 241 supported references have corresponding correct candidates.

## Submission contract

The candidate file declares literal values:

```python
MUSA_CPP_SRC = "..."
MUSA_DEVICE_SRC = "..."
MUSA_FUNCTIONS = ["op_name"]
```

`MUSA_CPP_SRC` registers `PYBIND11_MODULE(TORCH_EXTENSION_NAME, ...)` and each
name in `MUSA_FUNCTIONS`. The candidate defines `ModelNew.forward` and calls the
compiled function using `MUSA_EXTENSION.op_name(...)`. The evaluator injects
`MUSA_EXTENSION`; candidates do not import a private builder API. A custom-op
call must occur in cold, warmup, and timed forwards. One `.cpp` and one `.mu`
source are accepted in v1; the `.cpp` and `.mu` files use distinct stems so the
Torch-MUSA Ninja backend generates distinct object files.

The static checker rejects malformed declarations, unregistered or unused
custom functions, candidate Python syntax errors, and a small set of dangerous
Python imports/calls. This is not a sandbox. Candidate code and compiled native
extensions can execute arbitrary instructions; workers remove credential-like
environment variables but do not establish a network or OS security boundary.

## Build and evaluation behavior

- The builder uses `torch_musa.utils.musa_extension.MUSAExtension` and
  `BuildExtension`; outputs stay under the caller's cache directory and are not
  installed into the environment or system OPP.
- Cache identity includes candidate and extension source hashes, declared
  functions, builder schema, compile flags, Python/Torch/Torch-MUSA versions,
  `mcc` version, device name, and detected MUSA architecture. An exclusive
  per-key file lock protects concurrent builds. Failed attempt logs are kept.
- Candidate Python and compiler workers use environments with API keys, tokens,
  URL credentials, passwords, and similar variables removed.
- A candidate run requires a complete reference-audit manifest with exactly one
  matching `supported` record, the same official source hash, and no observed
  CPU fallback.
- Correctness runs the official input factory for each requested trial. It
  checks cold output, post-warmup output, and post-timing output against the
  reference; checks full nested output structure, shape, dtype, device, finite
  values and tolerance; and verifies that input tensors remain unchanged.
  Tensor comparisons are chunked to bound temporary memory. This rejects
  partial batches, wrong tails, all-zero outputs when the reference differs,
  and NaN/Inf outputs.
- Reference and candidate warmups are both run. Event measurements alternate
  reference-first and candidate-first pairs. Speedup uses the median of all
  Event samples and is present only after every trial is correct and the
  compiled extension was actually called.
- `--boundary-cases` runs registered small correctness-only inputs before the
  official trials. L1/P19 covers negative, signed-zero, positive, all-zero,
  and NaN/+Inf/-Inf values. L2/P12 covers zero, signed extremes and mixed
  positive/negative values with the model's actual feature width. Boundary
  outputs compare complete metadata and values; NaN/Inf masks and infinity
  signs must match the reference. Boundary timings are recorded as diagnostics
  and are excluded from speedup. An unregistered requested profile fails with
  `boundary_cases_unavailable`.

CLI entry point:

```bash
PYTHONPATH=src python -B scripts/evaluate_musa_candidate.py --task 1:19 --candidate examples/candidates/l1_p19_relu.py --reference-audit-manifest ../results/reference_full_20261129_210642/manifest.json --output-dir ../results/candidate-runs/l1p19-relu-run-001 --cache-root ../cache/musa-extensions --input-trials 2 --warmup 2 --repeats 5
```

Every run directory must be new. It preserves `candidate.py`, the pinned
`reference.py`, job/run metadata, the built `.so`, compile logs, worker logs,
and the structured result JSON. The compile cache can be reused across distinct
runs.

## Verification

CPU-only suite on the MUSA server: **47 tests passed**. It covers candidate
source validation, export/call consistency, cache-key separation, compiler flag
validation, credential scrubbing, reference-manifest gating, tensor-tree
correctness checks, and the existing inventory/audit/fallback checks.

A hardware smoke used the official L1/P19 ReLU input on one MTT S4000. The input
contains 1,610,612,736 FP32 values (6 GiB). Settings were one input trial, one
warmup, three Event samples, seed 7, and `atol=rtol=1e-3`.

| Check | Result |
|---|---:|
| Static contract | pass |
| MUSA extension build | pass |
| Cached rebuild on repeat run | hit |
| Extension load | pass |
| Cold / warm / post-timing correctness | pass; max absolute error 0 |
| Candidate input mutation | none observed |
| Compiled extension calls | 6 |
| Reference median Event | 18.072 ms |
| Candidate median Event | 28.380 ms |
| Speedup | 0.637x |

The candidate is correct but slower than the Torch-MUSA reference. This is a
single-task smoke result, not a performance characterization. Full records are
under `/root/autodl-tmp/dyj-musa/results/phase3_candidate_l1p19_20261130_r003/`;
the first failed build is also retained as
`.../phase3_candidate_l1p19_20261130_r001/` and records the Ninja object-name
collision that was fixed by distinct source stems.

## Known limits and next work

- Only the sample L1/P19 candidate has completed the hardware path. The evaluator
  has not yet been exercised on mixed-dtype outputs, mutable module state,
  non-contiguous custom outputs, scalar attributes, or representative L2/L3
  candidates.
- The P19 official inputs are nonnegative, so this smoke does not exercise the
  negative ReLU branch or explicit NaN/Inf inputs. Output finite checks are in
  place; dedicated edge-case coverage should be added before broad scoring.
- This is an initial public benchmark contract, not a guarantee of arbitrary
  candidate isolation. Run candidates only in controlled environments.
- The 241/250 reference audit remains a reference-execution result; it does not
  assert candidate compilation, correctness, or acceleration.
