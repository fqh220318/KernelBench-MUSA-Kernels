# v4 evidence tag correction (before approval)

- Date: 2026-11-29
- The first `kb-musa-v4-evidence` tag (object `654cb74`, commit `74523e3`) was created
  and then the technical fresh-clone check found that the global `*.log` ignore rule
  had excluded **46 batch stdout/stderr logs** from the tag tree while the evidence
  index already listed them (index 2486, tag tree 2440). The tag was therefore not
  self-consistent.
- Correction: the 46 logs were force-added with a gitignore negation for
  `evidence/kb_musa_release/**/*.log` (commit `bcb7238`), and the candidate tag was
  re-pointed to `bcb7238` (annotated tag object `1dcd7f8`). This happened **before
  maintainer approval and before any publication**; v1/v2/v3 tags were not touched.
- Verification after correction: a fresh clone of the tag contains 2487 files
  (index 2486 + the index itself), 46 logs, and `validate_release.py` / builder
  `--check` both pass on the fresh checkout.
- The evidence code/records are unchanged; only the packaging of the batch logs was
  fixed. Any future tag must never be re-pointed after approval/publication.
