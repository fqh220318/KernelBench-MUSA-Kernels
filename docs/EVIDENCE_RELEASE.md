# Evidence release layout (KB-MUSA v2)

All formal evidence lives outside the public repository, under a private evidence
root. The release pins:

- protocol: `kb-musa-v2`
- KB code commit: `release/release_identity.json: kb_commit` (the tree that produced
  the runs; tools/candidates are hash-gated in every record)
- evaluation repo commit: `de3c1efa054fdafebeb294c48aff91b4322029d1`
  (`fqh220318/MUSA_Operator_Compliance`, branch `release/musa-v2-deps`)
- upstream KernelBench commit: `8d037710795d00fb23b58a8d43d033ea8f44038e`
- device/snapshot: `release/release_identity.json`

## Directory layout

```text
<evidence-root>/
  runs/<run_id>/record.json        one record per executed cell
  EVIDENCE_SELECTION.json          explicit cell_id -> run_id mapping + record SHA-256
  EVIDENCE_INDEX.json              every formal file except the index itself
```

`EVIDENCE_SELECTION.json` is the only way a run enters the release. There is no
"latest run wins" rule: the builder reads exactly the selected `run_id` and rejects
ambiguous or duplicated selections.

History (v1 pilot evidence, auxiliary parity stability seeds) is stored outside the
formal root and is never read by the builder or validator.

## Rebuilding the release

```bash
python tools/make_selection.py --root . --evidence-root <ev>
python tools/gen_evidence_index.py --evidence-root <ev>
python tools/build_manifest.py --root . --evidence-root <ev>
python tools/validate_release.py --root . --evidence-root <ev>
python tools/numeric_report.py --root . --evidence-root <ev>
python tools/audit_products.py --root . --out verification/static_audit.json
```

`build_manifest.py --check` re-derives the control plane in memory and diffs it
against the committed files without writing.
