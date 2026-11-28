# Release requirements and open maintainer decisions (v3-rc)

## Paper type and scope

`candidate_dataset`; 250 tasks / 302 objects / 604-cell matrix; no performance,
ranking or speedup claim. KB-11 (performance chain) remains out of scope. Record:
`release/approvals/scope_protocol_20261128.md`.

## Legacy L1 license

The maintainer asserted explicit re-publication permission for the 100 `level1/`
legacy objects (R3-00). The maintainer is responsible for filing the supporting license
document before R3-10. The release documents all 100 as `unknown (legacy)` provenance;
disclosure is not itself a license. Until the supporting document is filed, public
release stays blocked at the maintainer gate.

## Venue, metadata and reviewer access

The target venue is not frozen. Therefore no Croissant file is generated and no
conference metadata compliance is claimed. When a venue is chosen, the maintainer will
generate/validate metadata with the official tooling and record the tool version and
output. Reviewer access is created by the maintainer under the venue's anonymity rules
and must be tested from a non-author, low-privilege view; keys are never shared.

## Public artifacts

- Code, schemas, tests and public sample commands: public repository
  `fqh220318/KernelBench-MUSA-Kernels` (branch `rework/formal-v3`).
- Problem inputs and comparison helper: public evaluation repository commit
  `de3c1efa054fdafebeb294c48aff91b4322029d1`.
- Private evidence: `kb-musa-v3-evidence` tag (not public).
- Environment: public CPU packages are recoverable; the three MUSA wheels are
  local/private artifacts documented in `docs/ENVIRONMENT.md` as unrecoverable without
  maintainer-provided artifacts or a prebuilt image digest.

## Remaining maintainer decisions

1. Merge `rework/formal-v3` into `main` and create the final `v3` annotated tag only
   after an independent review.
2. File the legacy L1 license basis.
3. Choose the target venue; generate Croissant only if required.
4. Create and test the reviewer read-only channel.
5. Assign the independent acceptance person (R3-08) for the final commit.
