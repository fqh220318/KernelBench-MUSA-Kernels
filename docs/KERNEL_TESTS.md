# Kernel-library tests and memory evidence (R2-07)

Command (approved MUSA window, MTT S4000):

```bash
KB_EVAL_REPO=/path/to/eval-checkout PYTHONPATH=/path/to/eval-checkout/src \
python -m unittest tests.test_kb_ops_musa -v
```

Result: **13 tests, OK (1 skipped)** in ~2.1 s after the shared extension was built.

Covered:

- `kb_unary` ops 0-14 spot checks (relu, sigmoid, tanh, exact-erf GELU, mish,
  hardswish, silu, clamp, leaky, exp, abs, neg) against torch on the same device;
- `kb_scale`;
- `kb_binary`: 0-dim/scalar, unidirectional and bidirectional broadcast, an
  explicitly non-contiguous positive-stride view, incompatible-shape rejection,
  unsupported-op rejection, dtype rejection;
- `kb_reduce`: sum/mean/amin/amax over a contiguous block, keepdim, flattened
  multi-dim reduction, non-contiguous-dim rejection, duplicate-dim rejection,
  out-of-range and empty-dimension rejection;
- `kb_softmax` and `kb_logsumexp` over valid dims, plus softmax out-of-range rejection.

Skipped:

- negative-stride rejection: MUSA tensors reject negative-step slicing/as_strided
  views before the kernel is called, so the kernel's own guard cannot be reached
  from a MUSA tensor. The guard remains in `tools/kb_ops_lib.py`
  (`negative strides are not supported`) and is covered by code review.

## Broadcast memory evidence

`tests/test_kb_ops_musa.py::test_broadcast_memory` runs
`kb_binary(a, b)` with `a=(1,64,1,1,1)` and `b=(1,1,1,256,256)`, i.e. a
67,108,864-byte output. Measurement with `torch.musa.max_memory_allocated`:

```json
{
 "device": "MTT S4000",
 "out_bytes": 16777216,
 "peak_growth_bytes": 16777216,
 "ratio": 1.0,
 "tolerance_ratio": 1.8
}
```

Peak growth equals the output size, so neither expanded input is materialized
(the stride-based broadcast is effective). The raw JSON is
`verification/kernel_memory.json`.

## Runtime kernel coverage

`tools/runtime_kernel_coverage.py` executed every L2/L3 primary candidate with
counting wrappers around the shared `_KB` functions:

- 150 candidates, 0 failures;
- 139 classify as `kernel` (at least one shared-kernel call), 11 as `port`
  (all torch/library calls, no shared-kernel call);
- each row is bound to the candidate SHA-256, a unique run_id, the tool SHA-256,
  KB/eval commits, device and snapshot; failures are `failed`, never `port`.

Raw: `verification/kernel_coverage.json`.
