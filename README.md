# KernelBench-MUSA-Kernels

> **私有仓库**：存放 KernelBench 题目的 **MUSA 实现候选（kernel candidates）**。
> 上游 KernelBench 题面（`KernelBench/level1|2|3`）**不在本仓库**，也不得复制进来。
> 每个候选的验证状态来自**已绑定**的目标设备证据；**`candidate_correctness_pass` ≠ `ported_verified`**。

## 1. 目录结构

```text
level1/problem_001..100/model_new.py   旧参考实现（legacy reference，来源见 docs/PROVENANCE.md）
level2/problem_001..100/model_new.py   L2 移植树（2026-11-27 最终：100 题统一 op-kernel — softmax/reduce/lse/norm/binary/scale/unary 走自定义 MUSA kernel，conv/linear/pool 走库；全部含 launch 错误检查与 dtype 守卫，见 docs/L2_AUDIT.md）
level3/problem_001..050/model_new.py   L3 全量移植（39 kernel + 9 port + 2 same-device；库基线在 solutions/l3_library/，见 docs/L3_AUDIT.md）
solutions/level1/problem_027/          新写/修复实现（RW-07，修复 MUSA selu 平台缺陷）
tools/verify_candidate.py              候选验证器（绑定哈希/设备/版本/seed/tolerance）
tools/build_manifest.py                重建 MANIFEST.json 与 verification/status.json
MANIFEST.json                          每文件 sha256 / bytes / provenance
verification/status.json               绑定验证快照（权威证据在私有评测仓）
docs/PROVENANCE.md                     来源、证据边界与"已验证什么/没验证什么"
```

## 2. 状态语义（必读）

- `candidate_correctness_pass`：候选在**指定 target device** 上跑通，且与上游 `Model` 的 CPU fp32 参考
  在**该次**容差合同下一致；只说明这一次绑定运行。
- `ported_verified`：**本仓库不自行授予**。它要求明确的 MUSA candidate + 正式 correctness 合同
  （逐题 tolerance/精度、独占锁、完整 binding），由评测仓的评审流程决定。
- 本仓库**不发布性能结论**：`verification/status.json` 里的 timing 只作运行观测，不是 benchmark。

## 3. 运行依赖

- MUSA 容器（本机验证环境：Python 3.10.8 / torch 2.2.0 / torch_musa 1.3.0+81caf0a / MTT S4000）。
- 评测仓的 `src`（提供 `kernelbench.musa_extension` 的 mcc 加载器）：

```bash
export KB_EVAL_REPO=/root/MUSA_Operator_Compliance
export PYTHONPATH=$KB_EVAL_REPO/src
```

## 4. 验证一个候选（示例）

```bash
PYTHONDONTWRITEBYTECODE=1 /root/miniconda3/envs/musa-phase25-musa/bin/python -B \
  /root/MUSA_Operator_Compliance/KernelBench/musa/tools/verify_candidate.py \
  --level 1 --ids 27 \
  --candidate-root /root/KernelBench-MUSA-Kernels/solutions/level1 \
  --out /root/MUSA_Operator_Eval_Private/evidence/kb_musa_v2/solutions/l1 \
  --snapshot musa-5f9d7b9dd1233a68 --trials 20
```

证据写入私有评测仓（不写入本仓库）；随后运行：

```bash
python3 tools/build_manifest.py --root . --evidence /root/MUSA_Operator_Eval_Private/evidence/kb_musa_v2
```

## 5. 边界

- 本仓库**不含**上游题面、隐藏数据、正式 baseline、排名或 GM；
- 不同 `device_instance_id` / snapshot 的证据**不得混表**；
- legacy reference 的 provenance 与已知限制见 `docs/PROVENANCE.md`；
- `level1/`、`level3/` 是旧参考，**不要修改**；L2 新实现位于 `level2/`，修复/替代实现放
  `solutions/level{1,3}/problem_<3 位>/model_new.py`；每题当前 arm 见 `level2/arms.json`。
