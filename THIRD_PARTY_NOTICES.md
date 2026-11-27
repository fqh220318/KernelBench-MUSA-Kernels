# Third-Party Notices

This repository (`KernelBench-MUSA-Kernels`) contains derivative material from the
upstream works below. The repository's own code and documentation are released under
the MIT license in `LICENSE`. Third-party components remain under their original
licenses.

| Component | License | Copyright | Affected files |
|---|---|---|---|
| KernelBench | MIT | (c) 2023 Anne Ouyang, Simon Guo, Azalia Mirhoseini, Scaling Intelligence Lab, Stanford University | L2/L3 candidate model/input code embedded in `level2/`, `level3/`, `solutions/l3_library/`; L1 problem specifications |
| Swin Transformer | MIT | (c) 2021, 2022 Microsoft; author Ze Liu | `level3/problem_029`, `level3/problem_030`, library baselines |
| minGPT | MIT | (c) 2022 Andrej Karpathy | `level3/problem_043`, `level3/problem_044`, `level3/problem_050`, library baselines |
| NetVLAD | Apache-2.0 | 2018 Antoine Miech | `level3/problem_046`, `level3/problem_047`, library baselines |
| cudaLLM (upstream evaluation tree only) | Apache-2.0 | 2025 Bytedance Ltd. and/or its affiliates | not redistributed in this repository |

License texts:

- MIT: `LICENSE` and `licenses/MIT.txt`
- Apache-2.0: `licenses/Apache-2.0.txt`

Upstream pin:

- KernelBench commit `8d037710795d00fb23b58a8d43d033ea8f44038e`
  (`https://github.com/ScalingIntelligence/KernelBench`)

Notes:

1. L2/L3 candidate files embed the upstream model class and `get_inputs`/`get_init_inputs`
   code (renamed and modified for MUSA). They are derivative works of KernelBench and are
   distributed under the KernelBench MIT license.
2. L3 problems 29/30, 43/44/50 and 46/47 additionally embed third-party model code as
   indicated above; the upstream copyright/license headers are retained in the candidate
   files.
3. The L1 legacy candidates (`level1/`) were produced by an external DeepSeek API
   generation process; the original model version, decoding parameters and licensing
   status are unknown. They are retained as legacy candidates only. See
   `docs/PROVENANCE.md` and `release/provenance.json`.
4. Per-file provenance (upstream path, SHA-256, generator, modifications, license) is
   machine-readable in `release/provenance.json` and is verified by
   `tools/validate_release.py`.
