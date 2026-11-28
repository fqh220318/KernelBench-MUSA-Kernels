# Release requirements and open maintainer decisions (v2-rc)

## Paper type

`candidate_dataset` (record: `release/approvals/paper_type_20261128.md`). No
performance, ranking or speedup claim is made. KB-11 (performance chain) is out of
scope.

## Target venue and Croissant

The target venue has not been frozen by the maintainer. Therefore:

- no Croissant metadata is generated and **no conference metadata compliance is
  claimed** by this release;
- `MANIFEST.json` is not a Croissant file and must not be presented as one;
- when the venue is chosen, the maintainer must either generate Croissant with the
  venue tool and keep the validation log, or record the venue's requirement source
  and mark it not applicable.

This is a documented, deliberate open decision, not an unreported gap: the release
text makes no metadata-compliance claim while the venue is undecided.

## Reviewer access

The formal evidence is in the private repository
`fqh220318/MUSA_Operator_Compliance_Private_2026` under tag `kb-musa-v2-evidence`. Reviewer
access is by maintainer-created read-only invitation. Do not share deploy keys or
personal SSH keys; the maintainer must create the invitation under the chosen
venue's anonymity rules and record a live access test before submission.

## Public artifacts

- Code, schemas, tests and public sample commands: public repository
  `fqh220318/KernelBench-MUSA-Kernels` (branch `rework/formal-v2`).
- Problem inputs and comparison helper: public evaluation repository commit
  `de3c1efa054fdafebeb294c48aff91b4322029d1` (branch `release/musa-v2-deps`).
- Private evidence: tag `kb-musa-v2-evidence` (not public).

## Remaining maintainer decisions

1. Merge `rework/formal-v2` into `main` and freeze the `v2` release tag.
2. Choose the target venue and decide Croissant applicability.
3. Create the reviewer access channel and record a live test.
4. Supply the final maintainer approval (R2-10 gate).
