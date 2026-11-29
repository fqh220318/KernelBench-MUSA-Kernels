# Evidence release layout (KB-MUSA v4)

All formal evidence lives outside the public repository under a private evidence root.
The release pins:

- protocol: `kb-musa-v4`
- evidence-code commit: `be22bad9f3c29b06c46de4eedb83d6bd7b0d7af1`; every record
  stores the same full commit (the tree that produced the runs is hash-gated)
- evaluation repo commit: `de3c1efa054fdafebeb294c48aff91b4322029d1`
- upstream KernelBench commit: `8d037710795d00fb23b58a8d43d033ea8f44038e`
- device/snapshot: `release/release_identity.json`
- evidence tag: `kb-musa-v4-evidence`; annotated object
  `1dcd7f8f26e835cfecdc2e26295a1136fb05072f`; commit
  `bcb7238e67b72e907ad785f70a993c39bedd8ffa`

## Directory layout

```text
<evidence-root>/
  runs/<run_id>/record.json        one record per executed cell
  runs/<run_id>/.child.json        child result payload (kept)
  runs/<run_id>/.child.out         child stdout (kept)
  runs/<run_id>/.child.err         child stderr (kept)
  batches/<batch_id>/batch.json    command, git/GPU/process snapshots, run_ids
  batches/<batch_id>/stdout.log    batch stdout
  batches/<batch_id>/stderr.log    batch stderr
  EVIDENCE_SELECTION.json          explicit cell_id -> run_id mapping + record SHA-256
  EVIDENCE_INDEX.json              every formal file except the index itself
```

The v4 tag tree has **2,487 files**; the index covers **2,486 files** (all files except
`EVIDENCE_INDEX.json`). It includes every historical/attempt directory under the formal
root. The validator strict-parses and schema-checks every formal JSON, not only the
selected record.

`EVIDENCE_SELECTION.json` is the only way a run enters the release. There is no
latest-wins rule: the builder reads exactly the selected `run_id`, rejects ambiguous
or duplicated selections, and verifies that `record_path` is a canonical relative
`runs/<run_id>/record.json` inside the root with no symlink escape.

The v4 matrix has 604 selected cells: 592 candidate passes, 8 L3 48/49 `cpu_fp32`
mismatches, 4 same-device parity passes, 0 blocked/unknown/timeout/missing. Eight
mismatches remain in the denominator; four parity records are a separate status and
are not candidate passes.

History (v1/v2/v3 evidence, auxiliary parity seeds) is stored outside the formal root
and is never read by the v4 builder or validator. The v1–v3 tags are immutable.

Tag note: the first v4 candidate tag object `654cb74` excluded 46 batch logs because
of the global `*.log` ignore rule. Before maintainer approval, the tag was re-pointed
to the corrected commit `bcb7238` / object `1dcd7f8`; see
`release/approvals/r4_evidence_tag_correction_20261129.md`. Do not use the old object.

## Rebuilding the release

```bash
python3 tools/make_selection.py --root . --evidence-root <ev>
python3 tools/gen_evidence_index.py --evidence-root <ev>
python3 tools/build_manifest.py --root . --evidence-root <ev> --eval-repo <eval>
python3 tools/validate_release.py --root . --evidence-root <ev> --eval-repo <eval>
python3 tools/numeric_report.py --root . --evidence-root <ev>
python3 tools/build_manifest.py --root . --evidence-root <ev> --eval-repo <eval> --check
```

`--check` is non-zero on errors, partial output or any diff; the builder never leaves a
silent partial release.
