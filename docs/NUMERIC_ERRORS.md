# Numeric Error Report (KB-MUSA v3 evidence, rendered with the v4 format)

This page is the historical v3 selection rendered by the current
`tools/numeric_report.py` (v4 family map and seven-column table). It is not a v4
evidence report: the v4 hardware window and its private evidence are still pending.
The counts and numbers below are the frozen v3 records.

Generated from the selected formal runs only (`EVIDENCE_SELECTION.json`).
Tolerance: atol=rtol=1e-2; relative error = max_abs_diff / max(max|ref|, 1e-12).
Families are read from `release/families.json`; no default fallback.

| level | records | pass | mismatch | parity | blocked | p50 | p90 | p99 | max |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 200 | 200 | 0 | 0 | 0 | 7.153e-07 | 6.104e-04 | 7.734e-01 | 1.125e+00 |
| 2 | 200 | 200 | 0 | 0 | 0 | 2.980e-06 | 1.030e-04 | 1.143e-01 | 2.678e+01 |
| 3 | 204 | 192 | 8 | 4 | 0 | 1.788e-07 | 3.457e-06 | 5.629e+14 | 2.139e+16 |

## Records with |max_abs_diff| > 1.0

| cell | family | result | max_abs | relative | ref scale | min margin |
|---|---|---|---:|---:|---:|---:|
| 3-048-library-s0-none-cpu_fp32 | recurrent | candidate_correctness_mismatch | 2.139e+16 | 2.110e-06 | 1.014e+22 | -3.515e+09 |
| 3-048-primary-s0-none-cpu_fp32 | recurrent | candidate_correctness_mismatch | 2.139e+16 | 2.110e-06 | 1.014e+22 | -3.515e+09 |
| 3-049-library-s0-none-cpu_fp32 | recurrent | candidate_correctness_mismatch | 5.629e+14 | 1.558e-07 | 3.613e+21 | -9.396e+06 |
| 3-049-primary-s0-none-cpu_fp32 | recurrent | candidate_correctness_mismatch | 5.629e+14 | 1.558e-07 | 3.613e+21 | -9.396e+06 |
| 3-048-library-s1-none-cpu_fp32 | recurrent | candidate_correctness_mismatch | 2.463e+14 | 2.099e-06 | 1.173e+20 | -3.448e+08 |
| 3-048-primary-s1-none-cpu_fp32 | recurrent | candidate_correctness_mismatch | 2.463e+14 | 2.099e-06 | 1.173e+20 | -3.448e+08 |
| 3-049-library-s1-none-cpu_fp32 | recurrent | candidate_correctness_mismatch | 4.508e+13 | 2.264e-06 | 1.991e+19 | -2.540e+06 |
| 3-049-primary-s1-none-cpu_fp32 | recurrent | candidate_correctness_mismatch | 4.508e+13 | 2.264e-06 | 1.991e+19 | -2.540e+06 |
| 2-065-primary-s0-none-cpu_fp32 | convolution | candidate_correctness_pass | 2.678e+01 | 9.426e-05 | 2.841e+05 | 2.814e+03 |
| 2-065-primary-s1-none-cpu_fp32 | convolution | candidate_correctness_pass | 2.209e+01 | 7.844e-05 | 2.817e+05 | 2.794e+03 |
| 1-004-primary-s0-none-cpu_fp32 | matmul | candidate_correctness_pass | 1.125e+00 | 4.278e-06 | 2.630e+05 | 2.618e+03 |

## Failed / blocked records

- `3-048-library-s0-none-cpu_fp32`: candidate_correctness_mismatch (metrics/gates failed)
- `3-048-library-s1-none-cpu_fp32`: candidate_correctness_mismatch (metrics/gates failed)
- `3-048-primary-s0-none-cpu_fp32`: candidate_correctness_mismatch (metrics/gates failed)
- `3-048-primary-s1-none-cpu_fp32`: candidate_correctness_mismatch (metrics/gates failed)
- `3-049-library-s0-none-cpu_fp32`: candidate_correctness_mismatch (metrics/gates failed)
- `3-049-library-s1-none-cpu_fp32`: candidate_correctness_mismatch (metrics/gates failed)
- `3-049-primary-s0-none-cpu_fp32`: candidate_correctness_mismatch (metrics/gates failed)
- `3-049-primary-s1-none-cpu_fp32`: candidate_correctness_mismatch (metrics/gates failed)
