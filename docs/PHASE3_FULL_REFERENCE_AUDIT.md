# Phase 3: complete Torch-MUSA reference audit

## Result

The process-isolated audit completed all **250** original Level 1-3 references on
one MTT S4000 device (`musa:0`). It recorded **241 supported references (96.4%)**
and **9 unsupported references (3.6%)** on the pinned source/environment. This is
reference coverage only; no candidate was compiled or evaluated, and no speedup
was measured.

| Level | Official task slots | Supported | Unsupported |
| --- | ---: | ---: | ---: |
| L1 | 100 | 100 | 0 |
| L2 | 100 | 92 | 8 |
| L3 | 50 | 49 | 1 |
| Total | 250 | 241 | 9 |

The nine unsupported official MUSA references fail because their requested
MUSA dispatch is missing in the current stack:

- L2/P4, P16, P22, P29, P35, P47, P87, P94: `aten::mish.out`.
- L3/P32: `aten::_transformer_encoder_layer_fwd`.

The auditor does not rewrite those models or silently substitute another
operator. The checked-in task manifest remains `not_audited`; audit status belongs
to the immutable run manifest and is not silently promoted to a release baseline.

## Fallback observation

All 241 references that executed successfully recorded
`no_observed_cpu_fallback` under the diagnostic forward. The observer records
Torch-dispatch CPU tensor math, MUSA-to-CPU tensor copies, CPU tensor creation,
scalar host synchronization, backend dispatch registration, and fallback warning
text. Five calibration controls passed before the full run. The evidence does not
prove that native C++ internals never execute CPU work; the run records that
limitation explicitly.

## Repeatability and resource limits

Two input seeds, two warmups and five MUSA Event samples per seed were used.
Output metadata and finite-value checks were performed on cold and post-warmup
outputs. A CPU value snapshot was compared for **117 supported tasks**. For the
other **124 supported tasks**, output bytes exceeded the 64 MiB snapshot budget,
so cold/post-warmup values were *not* compared. That skip is explicit per trial;
these records should be read as runtime/device/metadata support, not as a full
numerical repeatability guarantee. This snapshot limit was important for the
large L1 outputs and avoided cloning them on the GPU.

Event samples are reference timings only and must not be interpreted as
candidate performance or speedup. The run used Python 3.10.8, torch 2.2.0,
torch_musa 1.3.0+81caf0a, MTT S4000, Driver 2.7.0 and mthreads-gmi 1.14.0.

## Reproducible evidence

- Raw manifest: `/root/autodl-tmp/dyj-musa/results/reference_full_20261129_210642/manifest.json`
- Per-task results and worker logs: `/root/autodl-tmp/dyj-musa/results/reference_full_20261129_210642/l<level>p<id>/`
- Manifest SHA-256: `6048031d9d2619fd9fa02de338f623f245b2fbd4361fec17e55303ce63ed135b`
- Machine summary: `../results/reference_full_summary.json`
- Audit code snapshot: `/root/autodl-tmp/dyj-musa/results/reference_full_20261129_210642/auditor_source`
- Code/CPU-test log: `../results/bootstrap/fallback_cpu_tests.log`
- Hardware fallback calibration: `../results/bootstrap/fallback_hardware_controls.json`

The manifest is complete, all 250 records have independent worker outcomes,
worker source hashes match the frozen source snapshot, and the GPU is idle after
the audit. The original source repositories remained unchanged.

## Next

Before calling this a release-ready MUSA benchmark, the following remain:

1. decide the public status/policy for the nine unsupported references without
   changing official semantics;
2. decide whether sampled/tiled/hashed output repeatability is needed for large
   outputs, or keep the current checks explicitly metadata-only for them;
3. complete candidate-side correctness and a reusable MUSA extension build/load
   API, then benchmark candidate against Torch-MUSA reference on the same device;
4. package dependencies and run instructions so others can reproduce the
   environment; current MUSA wheels are vendor artifacts.
