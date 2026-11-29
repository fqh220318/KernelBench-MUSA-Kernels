# Release requirements and open maintainer decisions (v4-rc)

## Paper type and scope

`candidate_dataset`; 250 tasks / 302 objects / 604-cell matrix; no performance,
ranking or speedup claim. KB-11 (performance chain) remains out of scope. Records:
`release/approvals/r4_scope_protocol_20261128.md` and
`release/approvals/paper_type_20261128.md`.

## Legacy L1 license

The 100 `level1/` candidate `model_new.py` files were authored by the project team and
are licensed under the repository **MIT LICENSE**; copyright is held by
"KernelBench-MUSA-Kernels contributors". The signed decision is
`release/approvals/r5_legacy_license_20261129.md`; the scope is the 100-object
inventory in `release/approvals/r5_legacy_inventory.tsv`. This closes the legacy
license item. Other release gates (independent acceptance, MUSA environment, tag
acceptance, final maintainer decision) remain separate.

## Venue, metadata and reviewer access

No venue is selected: this is a **dataset-only release**. No Croissant file is
generated and no venue-specific metadata compliance is claimed. If a venue is chosen
later, the maintainer must generate/validate metadata with the official tooling, create
a low-privilege/anonymous review channel, and test it from a non-author view before
making any venue-compliance claim. Record: `release/approvals/r5_release_decisions_20261129.md`.

## Public artifacts

- Code, schemas, tests and public sample commands: public repository
  `fqh220318/KernelBench-MUSA-Kernels` (branch `rework/formal-v4`).
- Evidence-code commit bound by the 604 records:
  `be22bad9f3c29b06c46de4eedb83d6bd7b0d7af1`.
- Problem inputs and comparison helper: public evaluation repository commit
  `de3c1efa054fdafebeb294c48aff91b4322029d1`.
- Private evidence: `kb-musa-v4-evidence` tag (annotated object `1dcd7f8…`,
  commit `bcb7238…`; not public).
- Environment: public CPU packages are recoverable; the three MUSA wheels are
  local/private artifacts documented in `docs/ENVIRONMENT.md` as unrecoverable without
  maintainer-provided artifacts or a prebuilt image digest.

## Remaining maintainer decisions

1. Assign the independent acceptance person required by R5-05; DSH or a subagent
   cannot substitute. Only after that person signs the final candidate may the
   maintainer merge `rework/formal-v4` into `main` and create a final `v4` annotated
   tag.
2. The v4 tag correction was **accepted** (`654cb74` → `1dcd7f8`; see
   `release/approvals/r5_release_decisions_20261129.md`). No further tag moves are
   permitted; any future correction must create a new immutable tag.
3. The legacy L1 license basis is filed: MIT, 100-object inventory and signed
   decision in `release/approvals/r5_legacy_license_20261129.md`.
4. The venue decision is recorded as **NONE/dataset-only**; do not generate Croissant
   or claim venue compliance unless that decision changes.
5. A venue reviewer channel is therefore not applicable at this time.
6. The MUSA environment decision is **accepted non-recoverable** (path C); continue
   disclosing that limitation. No MUSA reproducibility or new hardware claim is made;
   R5-05 hardware sample remains incomplete unless separately provided later.
