# Kernel-library, generator and memory-evidence tests (R3-05)

This document covers `tests/test_kb_ops_musa.py`, the generator contracts of
`tools/gen_l3.py` / `tools/gen_l2_ops.py`, and the broadcast-memory evidence in
`verification/kernel_memory.json`.

## Commands

CPU-only (no MUSA import and no device probe; safe on a machine without a GPU
window):

```bash
KB_TEST_CPU_ONLY=1 python -m unittest tests.test_kb_ops_musa -v
```

MUSA window (MTT S4000). `KB_DEVICE_INSTANCE_ID` / `KB_SNAPSHOT_ID` are written
into the fresh memory record; when they are absent the fields are recorded as
`null` and the record is not complete evidence.

```bash
KB_EVAL_REPO=/path/to/eval-checkout PYTHONPATH=/path/to/eval-checkout/src \
KB_DEVICE_INSTANCE_ID=<id> KB_SNAPSHOT_ID=<snapshot> \
python -m unittest tests.test_kb_ops_musa -v
```

`KB_TEST_CPU_ONLY=1` must not be used to claim a MUSA pass: without the env var
the module imports `torchada` and probes `torch.musa.is_available()`, and the
whole `TestKernelLibrary` class is skipped otherwise.

## CPU coverage (no MUSA device)

| Area | What is asserted |
|---|---|
| `_KBUnary` template | inplace output is the *same object* as the input and mutates it (`x.copy_(out); return x`); non-inplace returns a new tensor and leaves the input untouched; `_kb_unary_inplace` helper behaves the same |
| `_kb_patch` | `nn.ReLU/ReLU6/LeakyReLU/SiLU/Hardswish(inplace=True)` keep the flag in `_KBUnary.inplace`; nested `nn.Sequential` children are patched; `nn.GELU()` / `approximate='none'` are replaced; `nn.GELU(approximate='tanh')` is left untouched (identity preserved) |
| inline AST rewrite | `F.relu(x)` becomes `_KB.kb_unary`; `F.relu(x, inplace=True)` becomes `_kb_unary_inplace(x, ...)`; `F.relu(x[0], inplace=True)` and dynamic `inplace=flag` keep the torch call; `F.gelu(x)` / `approximate='none'` are rewritten; `approximate='tanh'`, positional `'tanh'` and dynamic `approximate` keep the torch call |
| `_SlowMHA` | output/weights parity with `torch.nn.MultiheadAttention` on CPU for `batch_first` true/false, `need_weights`, `average_attn_weights`, 2-D bool/float `attn_mask`, `key_padding_mask`; explicit `NotImplementedError` for cross-attention (including `key=q, value!=q`), `is_causal`, `bias_k/bias_v`, `add_zero_attn`, `kdim/vdim != embed_dim`, 3-D `attn_mask` |
| generator CLI | `--level3-dir` / `--level2-dir` are required (argparse exits 2); missing/unknown ids, missing source dirs, file-as-`--out-root` and build failures exit nonzero; no output file is written on failure; successful writes go through a same-directory temp file + `os.replace` and leave no `.gen_*` temp files |
| evidence | `verification/kernel_memory.json` has the required schema, `theoretical_bytes == 16,777,216`, the documented protocol fields, and this document has the corrected arithmetic |

## MUSA coverage (skipped without a device)

`TestKernelLibrary` extends the R2-07 coverage:

- `kb_unary`: ops 0-14 spot checks, clamp, leaky, non-contiguous input, an
  empty `(0,3)` tensor, float64/float16/int32/bfloat16 rejection, and an
  inplace `_KBUnary` parity test (alias + mutation vs `F.relu`);
- `kb_scale`;
- `kb_binary`: 0-dim scalars, 1-element, unidirectional and bidirectional
  broadcast, empty `(0,3)` tensor, explicitly non-contiguous positive-stride
  view, negative-stride rejection (skipped when MUSA rejects such views first),
  incompatible shapes, invalid op, dtype rejection, and exception propagation
  (a failed check does not poison a following valid call);
- `kb_reduce`: sum/mean/amin/amax, keepdim, flattened multi-dim block, negative
  dims (`-1`, `-2`, `-3`, and a `[-2,-1]` block), non-contiguous input, empty
  non-reduced dimension, empty reduced dimension rejection,
  duplicate/non-contiguous/out-of-range dims, invalid op and dtype rejection;
- `kb_softmax`: dims `0,1,2,-1,-2,-3`, non-contiguous input, empty reduced dim,
  invalid `3` / `-4`, dtype rejection;
- `kb_logsumexp`: negative dims `-1,-2,-3` with both `keepdim` values, a
  non-contiguous input and dtype rejection. Out-of-range `kb_logsumexp` dims are
  **not** exercised:
  `kb_logsumexp` has no range check before indexing the size vector (a library
  limitation outside the R3-05 file scope), so the test would be undefined
  behaviour rather than a clean exception;
- `_SlowMHA` with the real `kb_softmax` in the kernel path, compared with torch
  on the same device;
- the broadcast-memory test described below.

Empty-input cases (`kb_unary`, `kb_binary` and `kb_reduce` with zero elements)
are asserted as "correct empty output **or** clean Python exception". The shared
library computes `ceil(n/256)` blocks, i.e. a zero grid for a zero-element
launch, so a launch-configuration rejection is the expected outcome on CUDA-like
runtimes; the test accepts either outcome and never silently tolerates a wrong
shape or corrupted data. This asymmetry is a library limitation (`kb_ops_lib.py`
is outside the R3-05 file scope).

## Inplace ReLU decision: supported

`nn.ReLU(inplace=True)` is supported, not rejected. `_KBUnary` was extended to
`_KBUnary(op, p0=0.0, p1=0.0, inplace=False)`:

```python
def forward(self, x):
    out = _KB.kb_unary(x, self.op, self.p0, self.p1)
    if not self.inplace:
        return out
    x.copy_(out)
    return x
```

This preserves both observable properties of the torch module: the return value
is the input object, and the input storage is mutated. The same rule is applied
to `nn.ReLU6`, `nn.LeakyReLU`, `nn.Hardswish` and `nn.SiLU` (all have an
`inplace` flag), and `F.relu(x, inplace=True)` is rewritten to the
`_kb_unary_inplace(x, op)` helper. A functional inplace call on a non-lvalue
(e.g. `F.relu(x[0], inplace=True)`) is left as the torch call, and an inplace
module call on a non-lvalue falls back to the original torch statement in
`gen_l2_ops.py`; neither case silently drops the mutation semantics.

Scope limit: the project evaluates forward inference candidates. Autograd graph
parity is **not** claimed; an in-place copy is not a differentiable replacement
for `relu_` on a graph-capturing tensor.

Regeneration: 15 of the 50 upstream L3 sources contain `nn.ReLU(inplace=True)`
(problems 5, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 24, 30) and 4 contain
`nn.ReLU6(inplace=True)` (problems 20, 21, 22, 23); both flags are preserved.
All 50 `level3/problem_*/model_new.py` kernel candidates were regenerated with
the new `_KBUnary`/`_kb_patch` template; problems 15/16 also now use
`_kb_unary_inplace` for their inline inplace ReLU. `solutions/l3_library` was
not regenerated in R3-05 (library baselines do not contain the kernel helper;
only the `_SlowMHA` rejection branches would differ), so its generator
provenance is one revision older.

Tests: `TestKBUnaryTemplate::test_inplace_aliases_and_mutates_input`,
`test_functional_inplace_helper_aliases`, `test_patch_records_inplace_flag`,
`TestFunctionalRewrite::test_relu_inplace_name`,
`TestGeneratorContracts::test_gen_l2_inplace_success`, and the MUSA
`TestKernelLibrary::test_inplace_unary_matches_torch`.

## GELU approximate mode

`kb_unary` op 3 implements the exact erf GELU only. Therefore:

- `nn.GELU()` and `nn.GELU(approximate='none')` are replaced by `_KBUnary(3)`;
- `nn.GELU(approximate='tanh')` is left as the original torch module in
  `_kb_patch`, and in `gen_l2_ops.py` the module call falls back to library
  dispatch (`self.gelu(x)`), preserving the tanh kernel;
- inline `F.gelu(x, approximate='tanh')`, positional `F.gelu(x, 'tanh')` and a
  dynamic `approximate=<name>` are left as torch calls.

No current L1-L3 corpus source uses `approximate='tanh'`; the guard is covered
by synthetic-source CPU tests so future sources cannot be silently converted to
exact erf.

## `_SlowMHA` support matrix

Supported (parity-tested on CPU against `torch.nn.MultiheadAttention`):
self-attention only, `batch_first` true/false, 2-D bool/float `attn_mask`,
`key_padding_mask`, `need_weights`, `average_attn_weights`, eval/no-dropout.

Explicitly rejected with `NotImplementedError` (never approximated):
cross-attention (`key` or `value` different from `query`), `is_causal=True`,
`bias_k`/`bias_v`, `add_zero_attn=True`, `kdim`/`vdim` different from
`embed_dim`, and 3-D `attn_mask`. Transformer encoder layers in the generated
models use self-attention with 2-D masks, so the supported path covers the
corpus; anything else fails loudly.

## Broadcast memory evidence

Inputs `a=(1,64,1,1,1)` and `b=(1,1,1,256,256)`, `dtype=float32`; the broadcast
binary output is `[1, 64, 1, 256, 256]` (the two 256 axes come from `b`, the
64-channel axis from `a`). The theoretical output size is

```
1 * 64 * 256 * 256 * 4 = 16,777,216 bytes (16 MiB)
```

The earlier prose used an 8x-inflated figure; the corrected value is
16,777,216 bytes. The R2-07 JSON already contained the correct `16777216`.

Protocol used by `TestKernelLibrary.test_broadcast_memory`:

| Field | Value |
|---|---|
| warmup | 3 iterations, then `torch.musa.synchronize()` |
| measured repeats | 5 iterations |
| synchronisation | `torch.musa.synchronize()` before and after each iteration |
| before | `torch.musa.empty_cache()`, `torch.musa.reset_peak_memory_stats()`, `before = torch.musa.memory_allocated()` |
| measurement | run `kb_binary(a,b,0)`, synchronise, `peak = torch.musa.max_memory_allocated()`, `growth = peak - before` |
| tolerance | `growth <= 1.8 * out_bytes`; `max_abs_diff <= 1e-5` |
| raw log | one JSON record per iteration (`iteration`, `before_bytes`, `peak_bytes`, `growth_bytes`, `max_abs_diff`), printed as `kernel_memory_raw_log: [...]` and stored in the JSON `raw_log`/`measurement.records` fields |
| run identity | `run_id` (`r305-mem-<uuid>`), `timestamp_utc`, tool SHA-256 (`tools/kb_ops_lib.py`, `tools/gen_l3.py`, `tools/gen_l2_ops.py`, `tests/test_kb_ops_musa.py`), `code_sha.git_head` |
| device | `device.name`, `device.device_instance_id`, `device.snapshot_id` (from `KB_DEVICE_INSTANCE_ID` / `KB_SNAPSHOT_ID`) |
| environment | Python/torch/torch_musa versions, platform, device count, plus the checked-in `environment.lock.json` |

Current status: **`hardware_pending`**. R3-05 was a CPU-only change window, so
`verification/kernel_memory.json` still carries the schema, shapes, dtype,
theoretical bytes and protocol but `measurement` is `null`, `run_id` is `null`
and `raw_log` is empty. The R2-07 legacy values (16,777,216 bytes peak growth,
ratio 1.0) are kept under `previous_measurement` with the explicit note that its
run_id/raw log/tool SHA were never recorded. The next MUSA window must run the
command above; the test then atomically rewrites
`verification/kernel_memory.json` with `status: "measured"`, a fresh `run_id`,
the raw per-iteration log, tool/code SHA and device/environment fields.

`environment.lock.json` recorded `python 3.10.8`, `torch 2.2.0`,
`torch_musa 1.3.0+81caf0a`, `driver 2.7.0`, `mthreads_gmi 1.14.0`,
`device_instance_id=gpu-05dad6a9ba800a3c`, `snapshot_id=msnap-37044f1ba114b322`
for the R2 evidence; these are provenance, not a fresh R3-05 probe.

## Runtime kernel coverage

`verification/kernel_coverage.json` (R2: 150 candidates, 0 failures, 139
`kernel` / 11 `port`) was **not** rerun in R3-05. Regenerating the 50 L3 kernel
candidates changes their bytes, so `kernel_coverage.json`, the `sha256` values
in `level3/arms.json` and `MANIFEST.json` are stale until the next
coverage/evidence window. No hardware claim is made from this document.

## Results

- CPU (R3-05, `KB_TEST_CPU_ONLY=1`): `python -m unittest
  tests.test_kb_ops_musa -v` → **exit 0, 72 tests, OK (skipped=28)**; the 28
  skips are the MUSA `TestKernelLibrary` methods (44 CPU tests executed).
- MUSA: `hardware_pending` for R3-05. The last recorded MUSA run (R2-07) was
  13 tests OK / 1 skipped against the previous, smaller test inventory.
