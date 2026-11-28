# Evidence release layout (KB-MUSA v3)

All formal evidence lives outside the public repository under a private evidence root.
The release pins:

- protocol: `kb-musa-v3`
- evidence-code commit: full commit in `release/release_identity.json`; every record
  stores the same full commit (the tree that produced the runs is hash-gated)
- evaluation repo commit: `de3c1efa054fdafebeb294c48aff91b4322029d1`
- upstream KernelBench commit: `8d037710795d00fb23b58a8d43d033ea8f44038e`
- device/snapshot: `release/release_identity.json`

## Directory layout

```text
<evidence-root>/
  runs/<run_id>/record.json        one record per executed cell
  EVIDENCE_SELECTION.json          explicit cell_id -> run_id mapping + record SHA-256
  EVIDENCE_INDEX.json              every formal file except the index itself
```

The index covers **every file** under the evidence root except `EVIDENCE_INDEX.json`
(including any historical/attempt directories). The validator strict-parses and
schema-checks every formal JSON, not only the selected record.

`EVIDENCE_SELECTION.json` is the only way a run enters the release. There is no
latest-wins rule: the builder reads exactly the selected `run_id`, rejects ambiguous
or duplicated selections, and verifies that `record_path` is a canonical relative
`runs/<run_id>/record.json` inside the root with no symlink escape.

History (v1/v2 evidence, auxiliary parity seeds) is stored outside the formal root and
is never read by the v3 builder or validator.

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
