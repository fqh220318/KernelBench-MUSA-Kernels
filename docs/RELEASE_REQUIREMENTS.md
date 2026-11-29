# Release requirements and open maintainer decisions (v4-rc)

## Paper type and scope

`candidate_dataset`; 250 tasks / 302 objects / 604-cell matrix; no performance,
ranking or speedup claim. KB-11 (performance chain) remains out of scope. Records:
`release/approvals/r4_scope_protocol_20261128.md` and
`release/approvals/paper_type_20261128.md`.

## Legacy L1 license

The maintainer asserted explicit re-publication permission for the 100 `level1/`
legacy objects. The supporting license document is **still not filed** (R4-09/R5-06).
The release documents all 100 as `unknown (legacy)` provenance; disclosure is not
itself a license. Until the supporting document is filed, public release stays blocked
at the maintainer gate.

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
3. File the legacy L1 license basis.
4. The venue decision is recorded as **NONE/dataset-only**; do not generate Croissant
   or claim venue compliance unless that decision changes.
5. A venue reviewer channel is therefore not applicable at this time.
6. Provide or decline a recoverable MUSA wheel/image recipe; if unavailable, continue
   disclosing that the hardware environment is not independently recoverable.
