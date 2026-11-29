# Environment and recoverability (KB-MUSA v4)

This page records the environment used by the v4 release candidate and states the
recoverability boundary: what is publicly installable, what is a private/vendor
artifact, what is a local build, and what has been lost. It complements
`environment.conda-explicit.txt`, `environment.pip-freeze.txt` and
`environment.lock.json`. It is not a replacement for the private evidence tag.

## 1. Target environment

| Item | Value | Notes |
|---|---|---|
| Python | 3.10.8 | conda package `python-3.10.8-h7a1cb2a_1` |
| torch | 2.2.0 | `torch.__version__ == "2.2.0"`; installed distribution metadata is `2.2.0a0+git8ac9b20` (MUSA build, not the public CPU build) |
| torch_musa | 1.3.0+81caf0a | distribution metadata is `1.3.0`; `torch_musa.__version__` is `1.3.0+81caf0a` |
| torchvision | 0.17.2+c1d70fe | local MUSA build |
| einops | 0.8.2 | PyPI public package |
| jsonschema | 4.23.0 | PyPI public package; pinned in CI |
| torchada | 0.1.74 | PyPI public package (MUSA compatibility layer) |
| Driver | 2.7.0 | host-provided, not a Python package |
| mthreads-gmi | 1.14.0 | host-provided, not a Python package |
| Device | MTT S4000 | single device |
| conda environment | `musa-phase25-musa` | name on the producing host; a fresh clone may use any name |

The exact host/device/snapshot values used to bind evidence are in
`release/release_identity.json` and `environment.lock.json`. They are identity
fields, not package download locations.

## 2. Artifact availability and SHA-256

The producing host was searched on 2026-11-28. The result is that only the public
CPU-side environment can be rebuilt from the recorded artifacts; the three MUSA
wheels are gone.

| Package | Class | Artifact | Size (bytes) | SHA-256 | Publicly rebuildable? |
|---|---|---|---:|---|---|
| Python 3.10.8 | public conda | `python-3.10.8-h7a1cb2a_1.conda` | 28,120,513 | `2573a9550c5dee662ed7865ca99211d0de3b10b8e936cfb976a2339206702fe5` | yes |
| torch 2.2.0 (CPU, CI) | public PyTorch index | `torch-2.2.0+cpu-cp310-cp310-linux_x86_64.whl` | 186,748,552 | `5f907293f5a58619c1c520380f17641f76400a136474a4b1a66c363d2563fe5e` | yes |
| torch 2.2.0 (MUSA) | local build | `torch-2.2.0a0+git8ac9b20-cp310-cp310-linux_x86_64.whl` | unknown (deleted) | unavailable | **no** |
| torch_musa 1.3.0+81caf0a | private/vendor artifact | `torch_musa-1.3.0-cp310-cp310-linux_x86_64.whl` | unknown (deleted) | unavailable | **no** |
| torchvision 0.17.2+c1d70fe | local build | `torchvision-0.17.2+c1d70fe-cp310-cp310-linux_x86_64.whl` | unknown (deleted) | unavailable | **no** |
| einops 0.8.2 | PyPI public | `einops-0.8.2-py3-none-any.whl` | 65,638 | `54058201ac7087911181bfec4af6091bb59380360f069276601256a76af08193` | yes |
| jsonschema 4.23.0 | PyPI public | `jsonschema-4.23.0-py3-none-any.whl` | 88,462 | `fbadb6f8b144a8f8cf9f0b89ba94501d143e50411a1278633f56a7acf7fd5566` | yes |
| torchada 0.1.74 | PyPI public | `torchada-0.1.74-py3-none-any.whl` | 173,434 | `faee96b343955e32c1590347437e78a5f3c01ceb5e3600d472a070f4155d4015` | yes |

Public artifact locations:

- Python 3.10.8:
  `https://repo.anaconda.com/pkgs/main/linux-64/python-3.10.8-h7a1cb2a_1.conda`
- CPU torch 2.2.0:
  `https://download.pytorch.org/whl/cpu/torch-2.2.0%2Bcpu-cp310-cp310-linux_x86_64.whl`
  (the index publishes the same `#sha256=` value shown above)
- einops 0.8.2:
  `https://files.pythonhosted.org/packages/2a/09/f8d8f8f31e4483c10a906437b4ce31bdf3d6d417b73fe33f1a8b59e34228/einops-0.8.2-py3-none-any.whl`
- jsonschema 4.23.0:
  `https://files.pythonhosted.org/packages/69/4a/4f9dbeb84e8850557c02365a0eee0649abe5eb1d84af92a25731c6c0f922/jsonschema-4.23.0-py3-none-any.whl`
- torchada 0.1.74:
  `https://pypi.org/pypi/torchada/0.1.74/json` (verify the wheel hash above)

The MUSA wheels' original local paths are intentionally not repeated as install
instructions. They were temporary files on the producing host; they are not
downloadable from this repository, PyPI, or a public package index.

### 2.1 Class definitions

- **PyPI public** / **public PyTorch index**: downloadable from a public index,
  with a published hash that can be verified after download.
- **public conda**: downloadable from `repo.anaconda.com`; the Python package is in
  `environment.conda-explicit.txt`.
- **private/vendor artifact**: `torch_musa` must come from a maintainer-controlled
  MUSA artifact source. The wheel is not in this repository and has no public
  checksum.
- **local build**: the MUSA torch and torchvision wheels were built locally from
  MUSA forks. Their version suffixes (`git8ac9b20`, `c1d70fe`, `81caf0a`) record
  commits, but the build recipe, compiler/SDK state, and wheel itself are not in
  this repository. A commit suffix alone does not make them reproducible.

## 3. Environment creation

### 3.1 CPU control plane (public; this is what CI verifies)

This is the only fully public reproduction path. It runs the schemas, builder,
validator, fixtures, static audit and strict-JSON checks. It has no MUSA runtime
and produces no hardware evidence.

```bash
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --no-cache-dir "jsonschema==4.23.0"
python -m pip install --no-cache-dir "torch==2.2.0" \
  --index-url https://download.pytorch.org/whl/cpu
```

Expected:

```text
torch 2.2.0+cpu
jsonschema 4.23.0
```

The CPU torch install is deliberate: `tests/test_kb_ops_musa.py` imports `torch` at
module import time, so test discovery needs a torch installation even when no MUSA
device is present. With CPU torch installed, discovery succeeds. CPU-safe kernel
and generator tests run; tests that need a MUSA device are skipped by
`@unittest.skipUnless(HAVE_MUSA, ...)`. At the time of writing, 44 CPU-safe tests
ran and 28 device tests were skipped in that module.

### 3.2 MUSA target environment (not publicly reproducible)

The public part can be created from the conda explicit list:

```bash
conda create -n kb-musa-v4 --file environment.conda-explicit.txt
conda activate kb-musa-v4
python -m pip install --no-cache-dir "einops==0.8.2" "jsonschema==4.23.0"
```

`torchada==0.1.74` is also a public PyPI package, but it declares `torch` as a
dependency. Install it **after** the MUSA torch wheel, never before: installing
`torchada` into an empty environment makes pip resolve `torch` from PyPI instead
of using the MUSA build.

`environment.conda-explicit.txt` pins Python 3.10.8 and the conda-provided base
packages only; it does not contain torch, torch_musa or torchvision.

The three MUSA wheels cannot be installed from public sources. There is **no
cache-free public install command** for them. They require maintainer-supplied
artifacts with the exact names and versions above; without those artifacts the
MUSA target environment cannot be recreated. A command of the following form is
valid only when the maintainer has supplied the wheelhouse; the placeholder is not
a path in this repository:

```bash
export KB_MUSA_WHEELHOUSE="<maintainer-supplied-wheel-directory>"
python -m pip install --no-cache-dir \
  "$KB_MUSA_WHEELHOUSE/torch-2.2.0a0+git8ac9b20-cp310-cp310-linux_x86_64.whl" \
  "$KB_MUSA_WHEELHOUSE/torch_musa-1.3.0-cp310-cp310-linux_x86_64.whl" \
  "$KB_MUSA_WHEELHOUSE/torchvision-0.17.2+c1d70fe-cp310-cp310-linux_x86_64.whl"
python -m pip install --no-cache-dir "torchada==0.1.74"
```

`torchada` must come after the torch wheel for the reason above.

No checksum can be verified for those files. If exact reproduction is required,
the maintainer must provide the wheels together with their SHA-256 values (or an
image digest). The current material is insufficient.

### 3.3 Verify the target versions

```bash
python - <<'PY'
import importlib.metadata as m
import torch
print("python", __import__("platform").python_version())
print("torch runtime", torch.__version__)
print("torch dist", m.version("torch"))
print("torch_musa dist", m.version("torch_musa"))
print("torchvision dist", m.version("torchvision"))
print("einops", m.version("einops"))
print("jsonschema", m.version("jsonschema"))
PY
```

Expected key values: `torch 2.2.0`, distribution `2.2.0a0+git8ac9b20`,
`torch_musa 1.3.0` (`1.3.0+81caf0a` at import time), `torchvision 0.17.2+c1d70fe`,
`einops 0.8.2`, `jsonschema 4.23.0`.

## 4. What `environment.pip-freeze.txt` and `environment.lock.json` are

`environment.pip-freeze.txt` is a frozen `pip freeze` snapshot of the producing
host, not an installable recovery recipe. It contains 19 `file://` entries:

- 3 deleted MUSA wheels under `/tmp`;
- 16 conda recipe build paths under `/croot`, `/tmp/build`, `/tmp/abs_*`,
  `/opt/conda` and `/home/builder` for packages that were originally installed by
  conda.

None of those paths exists on a fresh clone. In particular:

```text
torch       @ file:///tmp/...whl
torch_musa  @ file:///tmp/...whl
torchvision @ file:///tmp/...whl
```

must not be treated as download or installation instructions. Do **not** run
`pip install -r environment.pip-freeze.txt` as a recovery step: pip would fail on
the dead local paths. The file is useful as a version/audit archive and for
comparing an installed environment; the public packages in it can be installed
from their public indexes, and the MUSA packages require the private artifacts
described above.

`environment.lock.json` is the machine-readable summary (`kb_musa_environment_lock/3.0.0`,
protocol `kb-musa-v4`) generated from `release/release_identity.json` and
`release/release_spec.json` by `tools/gen_environment_lock.py`. It records the
resolved identity and versions; it does not contain wheel bytes or hashes.

## 5. Wheel / cache search record (2026-11-28)

Commands and observations on the producing host:

```text
$ ls -la /tmp/*.whl
ls: cannot access '/tmp/*.whl': No such file or directory

$ find /root/.cache -type f -name '*.whl'
(no output)

$ python -m pip cache list
No locally built wheels cached.

$ ls -ld /croot
ls: cannot access '/croot': No such file or directory
```

The pip HTTP cache was also inspected at search time: all large cached bodies were
identified by their zip `*.dist-info` entries; none contained `torch`,
`torch_musa` or `torchvision` metadata. The largest cached wheels/bodies were
`mkl-2023.0.0`, `litellm-1.104.2`, `cmake-3.25.2` and `intel_openmp-2023.1.0`.
The `torch` and `torchvision` distributions have deleted `direct_url.json` entries
pointing at `/tmp/*.whl`; no cached copy of those MUSA wheels remains.

The later CPU-only validation install downloaded the public `torch-2.2.0+cpu`
wheel into the pip cache. Its cached body hashes to
`5f907293f5a58619c1c520380f17641f76400a136474a4b1a66c363d2563fe5e`, matching the
public PyTorch index. That is the public CPU wheel, not the deleted MUSA build.

Conda package cache:

| Cached package | Size (bytes) | SHA-256 | Relevance |
|---|---:|---|---|
| `python-3.10.8-h7a1cb2a_1.conda` | 28,120,513 | `2573a9550c5dee662ed7865ca99211d0de3b10b8e936cfb976a2339206702fe5` | public Python 3.10.8 base |
| `pytorch-2.2.0-py3.10_cpu_0.tar.bz2` | 83,206,388 | `f9558466d3f5f77da7478cc47218000bb1611c854b98c580ea591b4f9b7f4229` | CPU-only conda package; not the MUSA torch build and not used by CI |
| `pytorch-mutex-1.0-cpu.tar.bz2` | 2,897 | `d48c964188ca49660d750cffd73698d217cf94e694cd51987f9f186425435e76` | conda CPU mutex; not a MUSA artifact |

No `torch_musa` or `torchvision` conda package is present in the cache.

## 6. Reproducibility boundary

| Scope | Reproducible now? | Evidence / limitation |
|---|---|---|
| CPU control plane: strict JSON, schemas, builder/validator, fixtures, static audit, CPU tests | **yes** | public wheels above; CI runs this |
| Public repository files (candidates, schemas, tools, tests, docs) | **yes** | this repository |
| MUSA runtime (`torch`, `torch_musa`, `torchvision`, driver 2.7.0) | **no** | wheels deleted; private/vendor artifact and local builds; no public hashes |
| MUSA hardware results / formal evidence | **no** | requires MTT S4000 plus the private evidence release; marked `hardware_pending` in CPU-only CI |
| Exact container image | **no** | image digest was not exposed on the producing host |

Consequences:

- A CPU CI run can prove the control plane and CPU-safe kernel tests, not MUSA
  behavior. MUSA-device tests that are skipped are `hardware_pending`; they are
  never reported as MUSA passes. CPU-safe test passes are not MUSA evidence.
- A release claim that needs MUSA evidence must carry the private evidence tag and
  the hardware window record; this document does not create such evidence.
- Rebuilding the exact MUSA environment requires new maintainer-supplied wheels
  or an image with a recorded digest. `environment.pip-freeze.txt` cannot supply
  them.

### R5-06 decision (2026-11-29)

The maintainer accepted **path C: the MUSA environment is not independently
recoverable**. Path A (original wheels) was not found; path B (private OCI image) is
not feasible on the current host (no container runtime/skopeo/conda-pack, 8.5 GB free).
This is a disclosed limitation, not an environment recovery. See
`release/approvals/r5_musa_environment_20261129.md`. No new hardware evidence or
reproducibility claim is created.
