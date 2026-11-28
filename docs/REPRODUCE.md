# Reproducing the v3 release candidate

## 1. Environments

- KB repo: `rework/formal-v3` at the frozen evidence-code commit recorded in
  `release/release_identity.json`.
- Evaluation repo: `fqh220318/MUSA_Operator_Compliance` commit
  `de3c1efa054fdafebeb294c48aff91b4322029d1` (branch `release/musa-v2-deps`).
- Upstream KernelBench: `8d037710795d00fb23b58a8d43d033ea8f44038e`.
- Public CPU: Python 3.10, torch 2.2.0 CPU, jsonschema 4.23.0 (see `docs/ENVIRONMENT.md`).
- Private MUSA: torch MUSA / torch_musa / torchvision are local/private artifacts; the
  exact wheels are documented as unrecoverable without maintainer-provided artifacts.

## 2. CPU control plane (no GPU)

```bash
python -m compileall -q tools tests
python -m unittest discover -s tests -p "test_*.py" -v
python tools/audit_products.py --root . --out verification/static_audit.json
```

`tests/test_control_plane_v3.py` builds a complete synthetic release (records,
selection, index, coverage, numeric, audit) and runs the real builder/validator plus
targeted counterexamples; it needs no private evidence. Kernel tests run CPU-safe
cases and skip MUSA cases explicitly when no device is present.

## 3. Release control plane (private evidence)

```bash
EV=/path/to/kb-musa-v3-evidence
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

## 4. GPU rerun (approved window)

```bash
export KB_EVAL_REPO=/path/to/eval-checkout
python3 tools/verify_candidate.py --root . --eval-repo "$KB_EVAL_REPO" \
  --evidence-root "$EV" --level 2 --ids 1 --candidate-root level2 --seed 0 \
  --timeout 1800
```

The runner checks the KB/eval tree is clean, uses the frozen contract tolerance, and
records raw output dtypes/shapes before any float conversion, full commits, the
dependency closure, device/snapshot and the local worst-error diagnostic.

## 5. Expected results

`verification/status.json` is the authoritative summary; the matrix is spec-expanded
to 604 cells (250 tasks x 2 seeds + 50 library x 2 seeds + 4 parity). Results are
reported as produced; no pass count is guaranteed.
