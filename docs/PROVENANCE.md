# 来源、证据边界与已知限制（当前发布口径）

> 本文件只描述当前 release 草案（`v1-draft`，分支 `rework/formal-v1`）。
> 历史状态见 `docs/history/`（后续迁移）与各文件 git 历史。
> 逐文件来源与哈希以 `release/provenance.json` 为准；发布状态以 `verification/matrix.json`
> 与 `verification/status.json` 为准（由 `tools/build_manifest.py` 确定性生成）。

## 1. 对象模型

- 250 个题位（L1 100 + L2 100 + L3 50），302 个候选/基线文件：
  - `primary_candidate` 250（`level1/`、`level2/`、`level3/`）；
  - `repair_candidate` 2（`solutions/level1/problem_027|033`，L1 27/33 的选定候选）；
  - `library_baseline` 50（`solutions/l3_library/`，L3 库派发基线 arm，不是自定义 kernel 候选）。
- 302 是候选文件数，不是独立任务数。

## 2. 各层来源

- **L1（legacy + repair）**：`level1/` 100 个文件来自 `MUSA_Operator_Compliance`
  的 `KernelBench/level1_musa/`，上游记录称其为 user-confirmed DeepSeek API 输出；
  原始模型版本与解码参数不可得，来源标注为 unknown。27/33 由 `solutions/level1/` 的
  新实现修复并作为该题选定候选；`level1/` 对应文件保留为 superseded。
- **L2（100）**：由 `tools/gen_l2_ops.py` 在本仓 commit `aff7fac` 生成；上游题面为
  KernelBench commit `8d037710795d00fb23b58a8d43d033ea8f44038e`。轻算子由自定义 MUSA
  kernel 实现，conv/linear/pool 等重算子走 torch_musa 库路径。
- **L3（50 + 50 基线）**：主候选由 `tools/gen_l3.py` 生成（全模型移植；激活/BN 模块与
  内联 `F.*`/softmax 走 MUSA kernel；MHA/Transformer 快路径改为等价 Python 参考路径）；
  第三方代码：Swin（29/30，MIT）、minGPT（43/44/50，MIT）、NetVLAD（46/47，Apache-2.0）。
  `solutions/l3_library/` 为 class-rename-only 库基线。
- **许可**：本仓 MIT（`LICENSE`）；第三方许可与版权见 `NOTICE`、`THIRD_PARTY_NOTICES.md`、
  `licenses/`。

## 3. 验证边界

- `candidate_correctness_pass` 仅表示候选与 CPU fp32 参考在给定 seed/输入下通过
  `atol=rtol=1e-2`；**不等于** `ported_verified`，不含性能结论。
- L1 已按 KB-06 用**冻结的 v1 runner**（`7a1bf680…`）全量重跑：seed0 + seed1 +
  27/33 修复解两 seed；当前矩阵 L1 共 200 格全部 `candidate_correctness_pass`。
  更早 runner 产生的历史记录保留在私有 evidence 历史中，不进入当前矩阵。
- L3 48/49（Mamba2）输出量级 ~1e20，CPU 与 MUSA 不可比；仅记录同设备 parity
  （`same_device_parity_pass`，`reference=musa_upstream`），**不计入** candidate pass。
- L3 的 arm 属性（kernel/port/port_same_device）以运行期证据为准；本草案中由
  `level3/arms.json` 与运行记录共同描述，KB-09 将改为完全由插桩记录生成。
- seed0/seed1 与输入变换分列于矩阵；失败、blocked、unknown、missing 不消失。
- 当前不发布性能/排名；KB-11 不适用（论文类型待定）。

## 4. 证据与发布控制面

- 原始证据在私有评测仓 `evidence/kb_musa_v2`、`evidence/kb_musa_audit`（当前 untracked，
  KB-02 将固定 release/tag）。
- `MANIFEST.json`：302 个对象 + 控制面文件，全部 SHA-256。
- `release/selected_candidates.json`：250 题位选定候选 + 50 library 基线。
- `verification/matrix.json`：554 个发布矩阵格（250×2 seed + 50 library + 4 parity），
  不含 latest-wins。
- `verification/status.json`：矩阵的确定性汇总（严格 JSON，无 NaN/Infinity）。
- `tools/validate_release.py`：fail-closed 校验器；`tests/` 覆盖 10 类非法样例。
