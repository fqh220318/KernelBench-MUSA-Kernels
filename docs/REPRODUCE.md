# Reproduce (v1 draft)

This repository is the public control plane of the KernelBench-MUSA v1 candidate release.
Correctness evidence is bound to a specific MUSA device; a fresh environment must re-run
the verification to produce its own evidence.

## 1. What is pinned

| Item | Value |
|---|---|
| KB repository | branch/commit recorded in the release tag (see `release/release_spec.json`) |
| Upstream KernelBench | `8d037710795d00fb23b58a8d43d033ea8f44038e` |
| Evaluation repo | `MUSA_Operator_Compliance` (provides `kernelbench` + upstream problem files) |
| Python | 3.10.8 |
| torch / torch_musa | 2.2.0 / 1.3.0+81caf0a |
| Device | MTT S4000, `device_instance_id=gpu-05dad6a9ba800a3c` |
| Snapshot label | `musa-5f9d7b9dd1233a68` |
| Extra dependency | `einops==0.8.2` (L3 48/49 import upstream Mamba2 code) |

## 2. Layout

```text
level1/                     100 L1 primary candidates (legacy + 27/33 superseded)
level2/                     100 L2 op-kernel candidates
level3/                      50 L3 port candidates (+ arms.json)
solutions/level1/           2 L1 repair candidates (27/33, selected)
solutions/l3_library/       50 L3 library baselines
release/                    release spec, selected candidates, provenance, contract
verification/               matrix, status, numeric report, audits
tools/                      generators, verifier, validator, build_manifest
schemas/                    JSON schemas
```

## 3. Verify a candidate

```bash
export KB_EVAL_REPO=/path/to/MUSA_Operator_Compliance
PYTHONPATH="$KB_EVAL_REPO/src" python3 tools/verify_candidate.py \
  --level 2 --ids 1 --candidate-root level2 \
  --out /tmp/evidence --snapshot musa-5f9d7b9dd1233a68 --trials 0
```

`--eval-repo <path>` is also accepted (the tool re-execs itself with `KB_EVAL_REPO` set).

## 4. Rebuild the release control plane

```bash
python3 tools/gen_provenance.py --root . \
  --upstream-root /path/to/KernelBench --legacy-root /path/to/level1_musa \
  --upstream-commit 8d037710795d00fb23b58a8d43d033ea8f44038e \
  --source-commit "$(git rev-parse HEAD)" --out release/provenance.json
python3 tools/build_manifest.py --root . \
  --evidence /path/to/evidence/kb_musa_v2 --audit-evidence /path/to/evidence/kb_musa_audit
python3 tools/validate_release.py --root . \
  --evidence /path/to/evidence/kb_musa_v2 --audit-evidence /path/to/evidence/kb_musa_audit
python3 -m unittest discover -s tests -p 'test_*.py'
```

## 5. CI

`/.github/workflows/ci.yml` runs the CPU-only checks: Python syntax, unit tests,
static product audit. MUSA hardware verification is a separate, controlled workflow
(see `docs/EVIDENCE_RELEASE.md`).

## 6. Boundaries

- Only FP32, eval mode, MTT S4000. No training, dynamic-shape, multi-GPU or non-MUSA claims.
- `candidate_correctness_pass` is not `ported_verified`; no performance claims in v1.
- L3 48/49 are parity-only (see `docs/NUMERIC_ERRORS.md` and the contract).
