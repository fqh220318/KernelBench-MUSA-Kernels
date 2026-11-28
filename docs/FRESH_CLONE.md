# Fresh-clone verification (KB-MUSA v3)

This document is the independent CPU-side acceptance procedure for the v3 release
candidate. Run it from a clean clone, not from a maintainer working copy. It does
not require a MUSA device, private evidence, or any path from the producing host.

See `docs/ENVIRONMENT.md` for artifact sources, hashes, and the public/private
recoverability boundary.

## 1. Clone and setup

```bash
git clone https://github.com/fqh220318/KernelBench-MUSA-Kernels.git
cd KernelBench-MUSA-Kernels
git checkout rework/formal-v3
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --no-cache-dir "jsonschema==4.23.0"
python -m pip install --no-cache-dir "torch==2.2.0" \
  --index-url https://download.pytorch.org/whl/cpu
```

The CPU torch install is required for test discovery: the MUSA kernel test module
imports `torch` at module import time. With CPU torch installed, discovery succeeds;
CPU-safe kernel/generator tests run, and tests that need a MUSA device are skipped
because `torch.musa.is_available()` is false.

Expected local versions:

```text
torch 2.2.0+cpu
jsonschema 4.23.0
```

Do not install the MUSA wheels from the paths in `environment.pip-freeze.txt`;
those are dead local paths from the producing host. See `docs/ENVIRONMENT.md`.

## 2. CPU control-plane checks

```bash
python -m compileall -q tools tests

# Control-plane valid + counterexample tests (no skips expected).
python -m unittest discover -s tests -p "test_control_plane_v3.py" -v

# Kernel/generator tests: CPU-safe tests run, MUSA-device cases skip.
python -m unittest discover -s tests -p "test_kb_ops_musa.py" -v

# Full discovery must succeed with CPU torch installed.
python -m unittest discover -s tests -p "test_*.py" -v

# Static product audit; syntax_bad must be 0.
python tools/audit_products.py --root . --out /tmp/static_audit.json
```

Expected:

- control-plane suite: `OK` with no failures or skips (33 tests at the time of
  writing);
- kernel/generator suite: `OK`; CPU-safe tests pass and only the
  `TestKernelLibrary` device cases skip. At the time of writing: 72 tests,
  44 CPU-safe passes, 28 skips — the skips are **not** a MUSA pass;
- full discovery: `OK` with no failures (105 tests, 28 skips at the time of
  writing; test counts may grow, but no failures are allowed and only MUSA-device
  tests may skip);
- static audit: `"syntax_bad": 0` (the audit may report known CUDA-token,
  launch-check, dtype-guard and contiguity findings; those are reported data, not
  this command's exit condition).

## 3. Build and validate a synthetic fixture

The control-plane tests already do this, but the explicit step below is also run
by CI:

```bash
python - <<'PY'
import shutil, sys, tempfile
sys.path.insert(0, "tests")
import fixtures

base = tempfile.mkdtemp(prefix="kbv3-fresh-clone-")
try:
    fx = fixtures.make_fixture(base)
    built = fixtures.run_builder(fx)
    assert built.returncode == 0, built.stdout + built.stderr
    checked = fixtures.run_validator(fx)
    assert checked.returncode == 0, checked.stdout + checked.stderr
    print("fixture builder+validator: OK")
finally:
    shutil.rmtree(base, ignore_errors=True)
PY
```

Expected: `fixture builder+validator: OK` with no private evidence and no MUSA
device.

## 4. Strict JSON release-artifact checks

```bash
python - <<'PY'
import glob, sys
sys.path.insert(0, "tools")
import strictjson
files = glob.glob("release/*.json") + glob.glob("verification/*.json") + ["environment.lock.json"]
for path in sorted(files):
    strictjson.load(path)
    print("ok", path)
if not files:
    raise SystemExit("no release JSON found")
PY
```

Expected: every listed file prints `ok`; duplicate keys, `NaN`, `Infinity` and
non-finite overflow values are rejected.

## 5. MUSA public sample (approved hardware window)

This section is run only on the approved MTT S4000 window, with the private
evaluation checkout. It is not part of CPU CI.

```bash
export KB_EVAL_REPO=/path/to/MUSA_Operator_Compliance
python tools/verify_candidate.py \
  --root . --eval-repo "$KB_EVAL_REPO" \
  --evidence-root /tmp/public-sample \
  --level 2 --ids 1 --candidate-root level2 --seed 0 \
  --timeout 1800
```

`KB_EVAL_REPO` must be checked out at the evaluation commit recorded in
`release/release_identity.json`.

Expected: one record under `/tmp/public-sample/runs/<run_id>/record.json` with
`result=candidate_correctness_pass`, `dtype_match=true`, `shape_match=true`, and
the release identity values for the device/snapshot.

## 6. What this proves / does not prove

- Proves: the public code, schemas, builder/validator, fixtures, CPU-safe kernel
  tests and CPU tests run without author-machine paths or untracked files.
- Proves: test discovery works with the pinned CPU torch and `jsonschema==4.23.0`.
- Does not prove: MUSA hardware behavior. MUSA-device tests are skipped on CPU;
  skipped is `hardware_pending`, never a pass. CPU-safe passes are not hardware
  evidence.
- Does not prove: the private formal evidence set. That set is released as a
  private evidence tag and validated only with the evidence root supplied by the
  maintainer.
