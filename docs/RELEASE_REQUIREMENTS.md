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

The target venue is not frozen. Therefore no Croissant file is generated and no
conference metadata compliance is claimed. When a venue is chosen, the maintainer will
generate/validate metadata with the official tooling and record the tool version and
output. Reviewer access is created by the maintainer under the venue's anonymity rules
and must be tested from a non-author, low-privilege view; keys are never shared.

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
2. Decide whether to accept that the v4 evidence tag was re-pointed before approval
   (`654cb74` → `1dcd7f8`). If not accepted, create a new immutable versioned tag and
   re-run the independent acceptance; do not move the tag again.
3. File the legacy L1 license basis.
4. Choose the target venue; generate Croissant only if required.
5. Create and test the reviewer read-only channel.
6. Provide or decline a recoverable MUSA wheel/image recipe; if unavailable, continue
   disclosing that the hardware environment is not independently recoverable.
