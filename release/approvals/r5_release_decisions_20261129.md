# R5 release decisions (partial, 2026-11-29)

> Maintainer decisions recorded during R5-06. This file is a decision record, not a
> legal opinion. R5-06 is **not** closed while license and MUSA-environment items
> remain pending.

## Venue / metadata / reviewer access

- Decision: **NONE — dataset-only release**.
- No Croissant file is generated and no venue-specific metadata compliance is claimed.
- Reviewer access for a venue is not applicable at this time. If a venue is selected
  later, the maintainer must generate/validate metadata with the official tooling,
  create a low-privilege/anonymous review channel, test it from a non-author view, and
  record the result before making a venue-compliance claim.

## v4 evidence tag correction

- Decision: **ACCEPTED**.
- Superseded tag object: `654cb74` (missing 46 batch logs; not to be used).
- Canonical tag: `kb-musa-v4-evidence`
- Annotated object: `1dcd7f8f26e835cfecdc2e26295a1136fb05072f`
- Commit: `bcb7238e67b72e907ad785f70a993c39bedd8ffa`
- Statement: the re-point happened before maintainer approval; the corrected tag is
  accepted. No further tag moves are permitted. If a future correction is needed, a
  new immutable tag must be created instead of moving this one.

## Legacy L1 license (100 objects)

- Status: **APPROVED — MIT (this repository)**.
- Decision: the maintainer confirmed the 100 `level1/problem_*/model_new.py` files were
  authored by the project team and are licensed under the root MIT LICENSE; copyright
  is "KernelBench-MUSA-Kernels contributors".
- Signed record: `release/approvals/r5_legacy_license_20261129.md`.
- Inventory: `release/approvals/r5_legacy_inventory.tsv` (100 objects; sha256
  `56e15c7b7823b65a63c287f242deeeab6b60a7a5bd0601ed37d70a8dd7be0948`).
- No object was removed or replaced; other release gates remain separate.

## MUSA environment

- Status: **ACCEPTED — path C, not independently recoverable**.
- Path A found no MUSA wheels; path B (private OCI image) is not feasible on the current
  host (no docker/podman/buildah/skopeo/conda-pack; 8.5 GB free).
- The maintainer accepted non-recoverability; record:
  `release/approvals/r5_musa_environment_20261129.md`.
- No MUSA environment reproducibility claim is made. Hardware evidence remains
  `hardware_pending`; R5-05 hardware sample remains incomplete unless separately
  provided later.
