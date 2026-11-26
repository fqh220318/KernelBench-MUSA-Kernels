# 来源、证据边界与已知限制

## 1. `level1/` 与 `level3/`（legacy reference）

- **来源**：`MUSA_Operator_Compliance` 公开仓的 `KernelBench/level1_musa/`（100 个题目录）
  与 `KernelBench/level3_musa/`（7 个题目录：28/30/31/32/43/44/50）。
  上游记录称其 provenance 为"**user-confirmed DeepSeek API outputs** committed as `level1_musa`"；
  原始 API 模型版本与解码参数在仓库中不可得。
- **移植状态**：`existing_reference_unverified`——文件存在不等于已验证。逐题未核 provenance、
  candidate API、correctness、编译方式与 source hash。
- **已知缺陷**：`level1/problem_027/model_new.py` 沿用了 MUSA 自带 `torch.selu` 的缺陷
  （正区间漏乘 `scale`，`selu(1.0)=1.0` 而 PyTorch 语义为 1.0507）；`level1/problem_033/model_new.py`
  实现的是 training-mode 批量统计而 KernelBench 用 eval 模式。两者的修正版分别在
  `solutions/level1/problem_027/` 与 `solutions/level1/problem_033/`，实测与参考逐点一致（max_abs 0.0）。
  其余 98 题在 official / shift / seed1 三组输入下均与 CPU fp32 参考一致（见 `docs/L1_AUDIT.md`）。
- **已知参考缺陷（非候选问题）**：L1 题 72 的 grouped ConvTranspose3d 历史记录显示 MUSA 参考实现
  本身有误（`deepseek_api_level1_musa_s4000_baseline/README.md`），本仓库不做改写。

## 1b. `level2/`（2026-11-26/27 第一轮 L2 MUSA 化）

- 100 题，全部由 `gen_l2_candidates.py` 自动生成：
  - **92 题 library_dispatch**：忠实复制上游 `Model` 并重命名为 `ModelNew`，经 torch_musa 库路径运行（无自定义 kernel）；
  - **8 题 hybrid_kernel_library**（题 4、16、22、29、35、47、87、94）：重算子走库，连续 elementwise 链
    （含 mish）编译为自定义 MUSA kernel，用于绕过 `aten::mish.out` 平台缺口。
- 结果：100/100 与 CPU fp32 参考一致；A 基线 92 pass / 8 blocked（mish），B 救援 8/8 pass。
- 生成器与复核细节见 `docs/L2_AUDIT.md`；`gen_report_library_arm.json` / `gen_report_fused_arm.json`
  记录每题策略与来源。
- 各题 `model_new.py` 为该题**当前最优通过实现**（A 或 B）；A 基线与 B 救援的原始记录都在私有 evidence 中。

## 2. `solutions/`（新实现）

- `solutions/level1/problem_027/model_new.py`：2026-11-26 新写，按 PyTorch 精确常量实现 SELU
  两分支（`scale=1.0507009873554805`、`alpha=1.6732632423543772`），用于绕过 MUSA 平台 selu 缺陷。
- `solutions/level1/problem_033/model_new.py`：2026-11-26 新写，保留 `nn.BatchNorm2d` 作参数/状态载体
  （same-seed 初始化与参考模型一致），用 MUSA kernel 实现 **eval 模式** running-stats 归一化，修正旧候选的
  training-mode 语义错误。
- 全量复验与体检结论见 `docs/L1_AUDIT.md`；新实现不得复制 `level*` 旧参考；完成验证后由评测仓决定是否升级状态。

## 3. 证据边界

- 本仓库只存**候选源码**与**派生索引**（`MANIFEST.json`、`verification/status.json`）。
  原始证据（逐题 JSON、timing、binding 字段）在私有评测仓 `evidence/kb_musa_v2/`，
  `verification/status.json` 中的 `evidence_path` 指向其相对路径。
- `candidate_correctness_pass` 只代表一次**绑定到具体 `device_instance_id` / snapshot** 的运行；
  不同设备实例或 snapshot 的记录不得混表，也不得跨设备比较。
- 本仓库没有、也不会发布：GM、逐题性能排名、正式 baseline、hidden 数据。
- 计时数据仅为运行观测（pilot 口径），不是 benchmark；v0 记录无 round 结构，`median_of_means`
  之类的说法在 v0 上不成立。

## 4. 已知平台缺口（截至 2026-11-26）

| 缺口 | 影响 | 现状 |
|---|---|---|
| `torch.selu` 正区间漏乘 `scale` | L1 题 27 对拍不一致 | 已在 `solutions/` 提供修复实现（pass, max_abs 0.0） |
| `aten::mish.out` 未注册 | L2 8 题 blocked | 未修，按缺口登记 |
| `aten::_transformer_encoder_layer_fwd` 未注册 | L3 题 32 blocked | 未修 |
| `einops` 缺依赖 | L3 题 48/49 blocked | 未修 |
