# Reproducing the v2 release candidate

## 1. Environments

- KB repo: `rework/formal-v2` at the commit in `release/release_identity.json`.
- Evaluation repo: `fqh220318/MUSA_Operator_Compliance` commit
  `de3c1efa054fdafebeb294c48aff91b4322029d1` (branch `release/musa-v2-deps`,
  contains `src/kernelbench/correctness.py`; no `KernelBench/` tree changes).
- Upstream KernelBench: `8d037710795d00fb23b58a8d43d033ea8f44038e`.
- Python 3.10.8, torch 2.2.0, torch_musa 1.3.0+81caf0a; see `environment.lock.json`
  and the two package lists for the recoverable environment.

## 2. CPU control plane (no GPU)

```bash
python -m compileall -q tools tests
python -m unittest discover -s tests -p "test_*.py" -v
python tools/audit_products.py --root . --out verification/static_audit.json
```

The control-plane tests build a synthetic evidence tree in a temp directory; they do
not need the private evidence or a MUSA device. MUSA kernel tests are skipped when
the device is unavailable.

## 3. Release control plane (private evidence)

```bash
EV=/path/to/kb-musa-v2-evidence
python tools/make_selection.py --root . --evidence-root "$EV"
python tools/gen_evidence_index.py --evidence-root "$EV"
python tools/build_manifest.py --root . --evidence-root "$EV"
python tools/validate_release.py --root . --evidence-root "$EV"
python tools/numeric_report.py --root . --evidence-root "$EV"
python tools/build_manifest.py --root . --evidence-root "$EV" --check
```

`build_manifest.py` refuses to write final artifacts when a required cell is missing
or a record fails a gate; it writes `*_partial.json` and exits non-zero instead.

## 4. GPU rerun (approved window)

Each cell is produced by:

```bash
export KB_EVAL_REPO=/path/to/eval-checkout
python tools/verify_candidate.py --root . --eval-repo "$KB_EVAL_REPO" \
  --evidence-root "$EV" --level 2 --ids 1 --candidate-root level2 --seed 0 \
  --timeout 1800
```

The runner checks the eval/KB tree is clean, writes one `runs/<run_id>/record.json`,
and stores identity/dependency hashes, metrics, and gates. `same_device_check.py`
wraps the same runner with `--reference musa_upstream_parity`.

## 5. Expected results

The committed `verification/status.json` is the authoritative summary; the matrix is
spec-expanded to 604 cells (250 tasks x 2 seeds + 50 library x 2 seeds + 4 parity).
Any difference between a rebuild and the committed files is reported by `--check`.
