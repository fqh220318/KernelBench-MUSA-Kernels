# Legacy L1 license decision (100 objects)

- Date: 2026-11-29
- Decision: **MIT (this repository)**
- Copyright holder: **KernelBench-MUSA-Kernels contributors**
- Scope: the 100 candidate files `level1/problem_*/model_new.py` listed in
  `release/approvals/r5_legacy_inventory.tsv` (100 objects; sha256
  `56e15c7b7823b65a63c287f242deeeab6b60a7a5bd0601ed37d70a8dd7be0948`).
- Authority: the maintainer confirmed that these 100 candidate implementations were
  authored by the project team and that the team has the right to license them for
  re-publication. This is a project decision record, not a legal opinion.
- License: the root `LICENSE` is the MIT License, copyright
  "Copyright (c) 2026 KernelBench-MUSA-Kernels contributors". No separate license text
  is added because the existing MIT LICENSE covers these files.
- Provenance: `release/provenance.json` records these 100 objects with license
  `MIT (this repository)` and a note referring to this decision. `NOTICE` section 5
  and `docs/PROVENANCE.md` were updated accordingly.
- Scope boundary: this decision covers only the 100 listed `level1/` candidate files.
  It does not change upstream KernelBench problem specifications, L2/L3 generated
  code, library baselines, or any third-party component.
- Effect: the legacy-license release gate is closed. Other gates (independent
  acceptance, MUSA environment, tag acceptance, final maintainer release decision)
  remain separate and are not satisfied by this record.
