# Provenance (KB-MUSA v3)

`release/provenance.json` maps every published candidate file to its source:

- upstream KernelBench project and commit (`8d037710795d00fb23b58a8d43d033ea8f44038e`);
- upstream file path and SHA-256 for unmodified ports;
- generator tool and evidence-code commit for generated candidates;
- modification notes (repair candidates, guards, kernel rewrites, inplace/GELU handling);
- license and third-party component (Swin/minGPT/NetVLAD where applicable).

## Object groups

| group | objects | origin |
|---|---:|---|
| `level1/problem_*` | 100 | **MIT (this repository)**: authored by the project team and licensed under the root MIT LICENSE (copyright 2026 contributors). The maintainer decision and the 100-object inventory are in `release/approvals/r5_legacy_license_20261129.md` and `release/approvals/r5_legacy_inventory.tsv`. Historical guard coverage is disclosed separately. |
| `solutions/level1` | 2 | hand-written repairs for L1 27/33; prior source of the repaired code unknown, recorded as repair candidates |
| `level2/problem_*` | 100 | `tools/gen_l2_ops.py` + `tools/kb_ops_lib.py` |
| `level3/problem_*` | 50 | `tools/gen_l3.py` (46 kernel products + 4 port products); v3 regenerated with inplace/GELU semantics preserved |
| `solutions/l3_library` | 50 | `tools/gen_l3.py --variant library` baselines |

`release/problem_hashes.json` pins the exact problem-file hashes from the evaluation
repo commit; a record whose problem hash differs is rejected.

## Historical limits

- All 100 `level1/` objects are disclosed as legacy-unknown, not only 27/33.
- L1 legacy guards are incomplete (68 without launch checks, 18 without dtype guards)
  and remain disclosed; they are not rewritten in v3.
- Heavy ops may dispatch to the shared library; runtime kernel coverage is reported
  separately and never counts as correctness or performance evidence.
