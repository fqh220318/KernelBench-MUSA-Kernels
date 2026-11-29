# MUSA environment decision: accepted non-recoverable (path C)

- Date: 2026-11-29
- Decision: **C — accept that the MUSA environment is not independently recoverable.**
- Decision maker: project maintainer (instruction recorded 2026-11-29).
- Scope: torch 2.2.0 MUSA build, torch_musa 1.3.0+81caf0a, torchvision 0.17.2+c1d70fe,
  and the host-provided MUSA driver 2.7.0 / mthreads-gmi 1.14.0.

## Evidence

- Path A (restore original wheels) unavailable: no torch/torch_musa/torchvision wheel
  under `/root`, `/usr/local`, `/opt`, `/tmp`, `/autodl-tmp`; conda pkgs contain only
  CPU `pytorch-2.2.0`; the pip HTTP cache contains only `torch-2.2.0+cpu`.
- Path B (private OCI image) is not feasible on the current host: no docker, podman,
  nerdctl, buildah, skopeo or conda-pack; only 8.5 GB free, and an image/registry would
  still need a clean-host pull + smoke test and cannot include the host driver.
- The boundary is already recorded in `docs/ENVIRONMENT.md` and
  `environment.pip-freeze.txt`; no new artifact is claimed.

## Boundary

- This decision does **not** make the MUSA environment reproducible and does **not**
  create new hardware evidence.
- The v4 CPU evidence, validator/builder and 604-cell matrix are unaffected.
- MUSA kernel tests remain `hardware_pending` where no approved device/window is
  available; the R5-05 hardware sample remains incomplete/blocked unless a separate
  environment is provided later.
- If wheels or a verified private image become available later, a new decision record
  and fresh smoke test are required; do not retroactively mark this path as recovered.
