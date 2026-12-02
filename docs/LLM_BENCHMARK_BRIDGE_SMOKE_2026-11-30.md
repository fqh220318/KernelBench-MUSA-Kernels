# LLM-to-KernelBench-MUSA bridge smoke (2026-11-30)

## Purpose

Verify that an unmodified model response can be submitted to the standalone
KernelBench-MUSA candidate evaluator, compiled on MUSA, checked against the
official Torch-MUSA reference, and timed. This is a direct LLM-to-benchmark smoke,
not a PyramidKernel integration or a performance study.

## Setup

- Model: `gpt-6-sol` through the caller-provided OpenAI-compatible endpoint.
- Device: one MTT S4000 (`mp_22`).
- Runtime: Python 3.10.8, PyTorch 2.2.0, torch_musa 1.3.0+81caf0a.
- Candidates: raw model responses; no human edits after generation.
- Evaluator: `scripts/evaluate_musa_candidate.py`, using the completed reference
  audit manifest and the MUSA extension builder.
- Each candidate was required to provide a binding, MUSA device source, exported
  function, and `ModelNew` call. The benchmark then enforced compiled-op call,
  correctness, boundary checks, input immutability, and MUSA Event timing.

## Results

| Task | Static/build/load | Correctness | Boundary cases | Reference median | Candidate median | Speedup |
|---|---|---|---:|---:|---:|---:|
| L1/P19 ReLU | pass | pass | 4/4 | 18.165 ms | 25.452 ms | 0.714x |
| L2/P12 Gemm + Multiply + LeakyReLU | pass | pass | 1/1 | 11.841 ms | 11.813 ms | 1.002x |

For both tasks, all compared values had max absolute error 0, the compiled
extension was called, and `result.json` recorded `status=correct`. L1/P19
boundaries covered mixed negative/zero/positive values, all-negative, all-zero,
and NaN/+Inf/-Inf. L2/P12 used the official initialized Linear weight/bias and a
small mixed-zero/signed-extreme input; the official input path ran two trials,
two warmups, and three Event samples per trial.

P12's small apparent gain is within the observed timing variability (some Event
samples are about 9.5 ms while most are near 11.8 ms). Treat `1.002x` as a
smoke result only, not evidence of a repeatable speedup. The candidate uses
`torch::addmm` for GEMM and a custom MUSA kernel for the multiplier +
LeakyReLU tail.

## Artifacts

- L1 raw LLM output: `/root/autodl-tmp/dyj-musa/results/llm_benchmark_bridge_p19_20261130_r002/candidate.py`
- L1 complete evaluator run: `/root/autodl-tmp/dyj-musa/results/llm_benchmark_bridge_p19_20261130_eval/`
- L2 raw LLM output: `/root/autodl-tmp/dyj-musa/results/llm_benchmark_bridge_p12_20261130/candidate.py`
- L2 complete evaluator run: `/root/autodl-tmp/dyj-musa/results/llm_benchmark_bridge_p12_20261130_eval/`

The result directories include candidate/reference snapshots, build metadata,
compiled extension, logs, and structured results. No API credential is stored
in these artifacts.

## Prompt transport observation

The initial request that embedded the full evaluator document was disconnected by
the relay. A short task-specific prompt containing only the submission contract
and official task source succeeded. This indicates the relay is usable, while
large prompt payloads should be avoided or compacted for this first integration.

## Framework integration status

The server has a PyramidKernel-MUSA checkout at
`/root/PyramidKernel-MUSA-versioned-c7c9388` and a KernelWeaver-MUSA checkout at
`/root/KernelWeaver-musa-port`. PyramidKernel's current MUSA evaluator is wired
to the separate MUSA operator-package judge and its task-package contracts. Its
MUSA scaffold currently emits `MUSA_CPP_SRC` + `MUSA_CU_SRC` and uses that
evaluator's `load_inline` wrapper. KernelBench-MUSA expects
`MUSA_CPP_SRC` + `MUSA_DEVICE_SRC` + `MUSA_FUNCTIONS` and its own content-addressed
builder/evaluator. These are related but currently distinct interfaces.

Both optimizer checkouts have pre-existing uncommitted changes, so this smoke did
not modify or run a framework search in either checkout. The direct LLM experiment
proves that the benchmark can serve as an evaluator for generated submissions; a
small explicit adapter is still needed before PyramidKernel can call it as its
search-time evaluator.
