# Reproducing the v4 release candidate

## 1. Environments

- KB repo: `rework/formal-v4`; the evidence-code commit bound by the records is
  `be22bad9f3c29b06c46de4eedb83d6bd7b0d7af1` (recorded in
  `release/release_identity.json`). The final R5 candidate commit is recorded in
  `reports/2026-11-29_KB_FIFTH_REWORK_COMPLETE.md`.
- Evaluation repo: `fqh220318/MUSA_Operator_Compliance` commit
  `de3c1efa054fdafebeb294c48aff91b4322029d1` (branch `release/musa-v2-deps`).
- Upstream KernelBench: `8d037710795d00fb23b58a8d43d033ea8f44038e`.
- Public CPU: Python 3.10, torch 2.2.0 CPU, jsonschema 4.23.0 (see `docs/ENVIRONMENT.md`).
- Private MUSA: torch MUSA / torch_musa / torchvision are local/private artifacts; the
  exact wheels are documented as unrecoverable without maintainer-provided artifacts.
- Protocol: `kb-musa-v4`.

## 2. CPU control plane (no GPU)

```bash
python -m compileall -q tools tests
python -m unittest discover -s tests -p "test_control_plane_v4.py" -v
python -m unittest discover -s tests -p "test_*.py" -v
python tools/audit_products.py --root . --out verification/static_audit.json
```

`tests/test_control_plane_v4.py` builds a complete synthetic release (records,
selection, index, coverage, numeric, audit) and runs the real builder/validator plus
targeted counterexamples; it needs no private evidence. Kernel tests run CPU-safe
cases and skip MUSA cases explicitly when no device is present.

Expected: 40 control-plane tests OK; full discovery 126 tests OK with 30 explicit
MUSA skips and 0 failures/0 errors (counts may grow; failures are not allowed).

## 3. Release control plane (private evidence)

The evidence root must be a read-only checkout of tag `kb-musa-v4-evidence`
(annotated object `1dcd7f8…`, commit `bcb7238…`), not a dirty working tree:

```bash
EV=/path/to/kb-musa-v4-evidence/evidence/kb_musa_release/kb-musa-v4
python3 tools/validate_release.py --root . --evidence-root "$EV" --eval-repo "$KB_EVAL_REPO"
python3 tools/build_manifest.py --root . --evidence-root "$EV" --eval-repo "$KB_EVAL_REPO" --check
```

For a rebuild from raw evidence only (maintainer workflow), the complete sequence is:

```bash
python3 tools/make_selection.py --root . --evidence-root "$EV"
python3 tools/gen_evidence_index.py --evidence-root "$EV"
python3 tools/build_manifest.py --root . --evidence-root "$EV" --eval-repo "$KB_EVAL_REPO"
python3 tools/validate_release.py --root . --evidence-root "$EV" --eval-repo "$KB_EVAL_REPO"
python3 tools/numeric_report.py --root . --evidence-root "$EV"
python3 tools/build_manifest.py --root . --evidence-root "$EV" --eval-repo "$KB_EVAL_REPO" --check
```

`build_manifest.py` refuses final artifacts when a required cell is missing or a record
fails a gate; it writes `*_partial.json` and exits non-zero. `--check` is non-zero on
errors, partial output or any diff.

## 4. GPU rerun (approved window only)

```bash
export KB_EVAL_REPO=/path/to/eval-checkout
python3 tools/verify_candidate.py --root . --eval-repo "$KB_EVAL_REPO" \
  --evidence-root "$EV" --level 2 --ids 1 --candidate-root level2 --seed 0 \
  --batch-id rerun-sample --timeout 1800
```

The runner checks the KB/eval tree is clean, uses the frozen contract tolerance, and
records raw output dtypes/shapes before any float conversion, full commits, the
dependency closure, device/snapshot and the local worst-error diagnostic. Integer and
boolean outputs are compared exactly on CPU tensors before the float path.

## 5. Expected results

`verification/status.json` is the authoritative summary; the matrix is spec-expanded
to 604 cells (250 tasks x 2 seeds + 50 library x 2 seeds + 4 parity). The v4 evidence
contains 592 candidate passes, 8 L3 48/49 `cpu_fp32` mismatches, 4 same-device parity
passes, and 0 blocked/unknown/timeout/missing. Results are reported as produced; no pass
count is guaranteed for a future rerun.
