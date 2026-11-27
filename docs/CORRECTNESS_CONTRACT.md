# Correctness Contract (v1 draft)

Machine-readable source: `release/correctness_contract.json`.
Protocol version: `kb-musa-v1`.

## Global gates

| Gate | Value | Behaviour |
|---|---|---|
| Tolerance | `atol=0.01`, `rtol=0.01` | compared with upstream `compare_outputs` |
| Max-abs policy | `unbounded` (pilot) | `max_abs_diff` reported per record; large values reviewed in `docs/NUMERIC_ERRORS.md` |
| dtype | FP32 only | `dtype_match=false` is a **gate** (blocked), never a pass |
| shape | output shapes must match | shape mismatch is a mismatch |
| device | MTT S4000, `gpu-05dad6a9ba800a3c` | evidence must match |
| snapshot | `musa-5f9d7b9dd1233a68` | evidence must match |
| runner | current `tools/verify_candidate.py` SHA-256 | other runners are `legacy_unreproducible` |
| mode | eval, `torch.no_grad()` | training-mode is out of scope |
| seeds | official 0 + independent 1 | both required for primary/repair cells |
| input transform | `none` | shift/scale are audit-only, not part of v1 pass |

## Reference types

- `cpu_fp32` — the upstream `Model` on CPU, FP32; counts toward candidate passes.
- `musa_upstream_parity` — the upstream `Model` on the MUSA device; used only for L3 48/49
  and **never** counted as a CPU-reference pass. Reported as `same_device_parity_*`.

## Matrix requirements

- primary/repair candidates: seed 0 and seed 1 cells, reference `cpu_fp32`;
- L3 library baselines: seed 0 cell, reference `cpu_fp32`;
- L3 48/49: primary and library parity cells, reference `musa_upstream_parity`.

## Change control

Any change to tolerance, reference type, seeds, input transforms or dtype gates invalidates
all affected evidence and requires a protocol version bump plus an explicit migration
report. `candidate_correctness_pass` ≠ `ported_verified`; promotion is a reviewed decision.

## Known scope limits

- Level 4, non-FP32 dtypes, training mode, dynamic shapes, multi-GPU and non-MTT-S4000
  hardware are out of scope.
- Heavy operators (conv/linear/pool/LSTM/GRU) remain on torch_musa library paths (hybrid).
- L1 legacy candidates carry unknown generation provenance.
