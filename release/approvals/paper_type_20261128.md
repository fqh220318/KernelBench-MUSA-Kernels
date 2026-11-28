# Paper type decision — candidate dataset (v2-rc)

- Date: 2026-11-28
- Protocol: kb-musa-v2 (historical first-round decision; v3 scope/protocol in scope_protocol_20261128.md)
- Decision: **candidate_dataset**. No performance leaderboard or speedup claim is made in
  v2-rc; KB-11 (performance chain) is not applicable.
- Decision process: the rework guide requires a paper-type choice before freezing the
  matrix. The project maintainer delegated this decision to a multi-agent review during the
  second rework ("遇到限制和问题自动拉起多智能体团队思考解决"). Three independent roles were
  convened (dataset advocate, benchmark advocate, methods/reproducibility reviewer); all
  returned the same recommendation.

## Role summaries

- Dataset advocate: the artifacts support a dataset paper (object model, provenance,
  selection table, correctness matrix); a benchmark paper would require the full KB-11
  chain, which does not exist.
- Benchmark advocate: no usable performance evidence (pilot timings lack device/run
  identity and exclusive-GPU protocol; L1/L2 have no baselines and heavy ops measure the
  library rather than the candidate); KB-11 would need ~1800 cells and 2–3 weeks, and must
  wait for a frozen pass set. Recommendation: dataset paper first, benchmark chain as a
  separate future ticket.
- Methods reviewer: no performance evidence; pilot timing cannot be upgraded; the 554-cell
  matrix is still pilot-contract and the old validator accepted invalid samples, so the
  release must be framed as a candidate dataset with explicit correctness/coverage/repro
  claims only.

## Consequences

- v2-rc claims are limited to dataset/provenance/correctness/coverage/reproducibility.
- KB-11 stays out of scope; `performance_claims=false` in `release_spec.json`.
- README/dataset card must not contain performance, ranking or speedup claims.
