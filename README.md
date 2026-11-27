# KernelBench-MUSA-Kernels

MUSA (MTT S4000) implementations for **KernelBench Level 1–3**, packaged as a candidate
dataset with machine-readable provenance, a frozen verification matrix and a fail-closed
validator.

> Status: **v1 release candidate (draft)**. `candidate_correctness_pass` is not
> `ported_verified`; this repository makes **no performance/ranking claims**.

## Scope

- 250 tasks: L1 100, L2 100, L3 50.
- 302 candidate/baseline files:
  - 250 `primary_candidate` (`level1/`, `level2/`, `level3/`);
  - 2 `repair_candidate` (`solutions/level1/problem_027|033`, selected for L1 27/33);
  - 50 `library_baseline` (`solutions/l3_library/`, L3 library-dispatch arm).
- FP32, eval mode, MTT S4000. Level 4, training, dynamic shapes and multi-GPU are out of scope.

## Implementation kinds

- L1: 100 MUSA kernels (legacy DeepSeek-API candidates + 2 repaired implementations).
- L2: op-kernel candidates — activations/norms/softmax/reductions/binary ops are custom
  MUSA kernels; conv/linear/pool use torch_musa library paths.
- L3: full-model ports; activation/BatchNorm modules and inline `F.*`/softmax are MUSA
  kernels; transformer/MHA fused fast paths without MUSA kernels are bypassed with an
  equivalent Python reference path; conv/linear/pool/LSTM/GRU stay on library paths.
  L3 48/49 are numerically unstable and are **parity-only**.

## Release control plane

| File | Purpose |
|---|---|
| `release/release_spec.json` | frozen scope, protocol version, matrix requirements |
| `release/selected_candidates.json` | selected candidate per task + library baselines |
| `release/provenance.json` | per-file upstream commit/path/sha256, generator, license |
| `release/correctness_contract.json` | tolerance, dtype/shape/device gates, references |
| `MANIFEST.json` | all 302 objects + control files, SHA-256 |
| `verification/matrix.json` | 554 cells (2 seeds primary/repair, seed0 library, parity) |
| `verification/status.json` | deterministic summary of the matrix (strict JSON) |
| `schemas/` | JSON schemas for evidence and status |
| `tools/validate_release.py` | fail-closed validation of the whole control plane |
| `tools/build_manifest.py` | deterministic regeneration of the control plane |
| `tools/verify_candidate.py` | the single official verification entry point |

## Quick start

```bash
python3 tools/validate_release.py --root . \
  --evidence /path/to/evidence/kb_musa_v2 --audit-evidence /path/to/evidence/kb_musa_audit
python3 -m unittest discover -s tests -p 'test_*.py'
```

Full reproduction (environment, device binding, evidence) is in `docs/REPRODUCE.md`.

## Documentation

- `dataset_card.md` — composition, construction, intended use, limitations.
- `docs/CORRECTNESS_CONTRACT.md` — correctness protocol and gates.
- `docs/NUMERIC_ERRORS.md` — generated numeric error report.
- `docs/PROVENANCE.md` — source/license/evidence boundaries.
- `docs/REPRODUCE.md`, `docs/EVIDENCE_RELEASE.md` — reproduction and private evidence.
- `docs/L1_AUDIT.md`, `docs/L2_AUDIT.md`, `docs/L3_AUDIT.md` — per-level implementation notes.
- `docs/history/` — superseded audit reports.

## Licensing

Repository code: MIT (`LICENSE`). Third-party: KernelBench (MIT), Swin Transformer (MIT),
minGPT (MIT), NetVLAD (Apache-2.0). See `NOTICE` and `THIRD_PARTY_NOTICES.md`.

## Access

The repository is private during review. Reviewers are granted read access by the
maintainers; the code and shareable data are released publicly at camera-ready. Hidden
assets and private evidence remain under controlled access.

## Citation

See `CITATION.cff`.
