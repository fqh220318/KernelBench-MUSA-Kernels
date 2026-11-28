# Fresh-clone verification (KB-MUSA v2)

This document is the independent CPU-side acceptance procedure for the v2 release
candidate. It must be run from a clean clone, not from the author's working copy.

## 1. Clone and setup

```bash
git clone https://github.com/fqh220318/KernelBench-MUSA-Kernels.git
cd KernelBench-MUSA-Kernels
git checkout rework/formal-v2
python3 -m venv .venv && . .venv/bin/activate
python -m pip install --upgrade pip jsonschema==4.23.0
```

## 2. CPU control-plane checks

```bash
python -m compileall -q tools tests
python -m unittest discover -s tests -p "test_*.py" -v
python tools/audit_products.py --root . --out /tmp/static_audit.json
```

Expected: 30 tests pass (20 control-plane cases + 10 MUSA-kernel cases skipped
when no MUSA device); the static audit reports `syntax_bad=0`.

The control-plane test suite builds a synthetic evidence tree in a temporary
directory and exercises `tools/build_manifest.py` and `tools/validate_release.py`
against one valid and nineteen invalid fixtures. It needs no private evidence.

## 3. Release-artifact checks (public data only)

```bash
python - <<'PY'
import glob, sys
sys.path.insert(0, "tools")
import strictjson
for path in sorted(glob.glob("release/*.json") + glob.glob("verification/*.json")):
    strictjson.load(path)
    print("ok", path)
PY
```

## 4. MUSA public sample (approved hardware window)

```bash
export KB_EVAL_REPO=/path/to/MUSA_Operator_Compliance   # commit de3c1ef or later
python tools/verify_candidate.py \
  --root . --eval-repo "$KB_EVAL_REPO" \
  --evidence-root /tmp/public-sample \
  --level 2 --ids 1 --candidate-root level2 --seed 0 \
  --timeout 1800
```

Expected: one record under `/tmp/public-sample/runs/<run_id>/record.json` with
`result=candidate_correctness_pass`, `dtype_match=true`, `shape_match=true`,
and the release identity values for the device/snapshot.

## 5. What this proves / does not prove

- Proves: the public code, schemas, builder/validator, fixtures and sample
  verification run without author-machine paths or untracked files.
- Does not prove: the private formal evidence set. That set is released as a
  private evidence tag (`kb-musa-v2-evidence`) and validated only with the
  evidence root supplied by the maintainer.
