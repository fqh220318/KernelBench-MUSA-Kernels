# Provenance (KB-MUSA v2)

`release/provenance.json` maps every published candidate file to its source:

- upstream KernelBench project and commit (`8d03771...`);
- upstream file path and SHA-256 (for unmodified ports);
- generator tool and source commit (for generated candidates);
- modification notes (repair candidates, guards, kernel rewrites);
- license and third-party component (Swin/minGPT/NetVLAD where applicable).

## How the files were produced

| group | objects | origin |
|---|---:|---|
| `level1/problem_*` | 100 | upstream KernelBench ports (L1 27/33 use `solutions/level1` repair files) |
| `level2/problem_*` | 100 | `tools/gen_l2_ops.py` + `tools/kb_ops_lib.py` |
| `level3/problem_*` | 50 | `tools/gen_l3.py` (46 kernel products + 4 port products) |
| `solutions/level1` | 2 | hand-written repairs for L1 27/33 |
| `solutions/l3_library` | 50 | `tools/gen_l3.py --variant library` baselines |

`release/problem_hashes.json` pins the exact problem-file hashes from the
evaluation-repo commit above; a record whose problem hash differs is rejected.

## Historical limits

- L1 27/33 repair files keep an unknown prior provenance; they are published as
  repair candidates with this note, not as fresh upstream ports.
- L1 candidates 1-100 include legacy guards (68 without launch checks, 18 without
  dtype guards). This is disclosed; they are not rewritten in v2-rc.
- Heavy ops (L2/L3) may dispatch to the shared library; runtime kernel coverage is
  reported separately and never counts as correctness or performance.
