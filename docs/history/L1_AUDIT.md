# L1 全量复验与算子体检（2026-11-26）

> 范围：本仓库 `level1/` 的 100 个 MUSA 候选 + `solutions/level1/` 新解。
> 证据：私有评测仓 `evidence/kb_musa_v2/`（official、solutions）与 `evidence/kb_musa_audit/`（shift、seed1）。
> 绑定：device `gpu-05dad6a9ba800a3c` / snapshot `musa-5f9d7b9dd1233a68`。
> `candidate_correctness_pass` ≠ `ported_verified`；本页不构成性能结论。

## 1. 结果

| 口径 | 题位 | pass | mismatch | 说明 |
|---|---:|---:|---:|---|
| official（原始输入，seed 0） | 100 | 98 | 2 | 27、33 |
| shift（x−0.5） | 100 | 97 | 3 | 27、33 + 98（NaN 伪失败） |
| seed1（独立随机） | 100 | 98 | 2 | 27、33 |
| `solutions/` 修复解 | 2 | 2 | 0 | 27、33，max_abs 0.0 |

- 100/100 可编译、可执行；98 题与 CPU fp32 参考一致。
- 误差分布：28 题 bit-exact；62 题 ≤1e-3；7 题 (1e-3, 0.1]；3 题 >0.1（4、6 为大量级归约，
  相对误差 4–6e-6；33 为语义缺陷）。
- `shift` 的 98 号是测试域伪失败（`log(负数)=NaN`，NaN 掩码与参考一致，`equal_nan` 通过）。

## 2. 两个真实缺陷与修复

| 题 | 缺陷 | 根因 | 修复 |
|---|---|---|---|
| 27 SELU | 正区间结果少了 `scale`（0.0507 偏差） | **MUSA `torch.selu` 平台缺陷**（`selu(1.0)=1.0`），旧候选照抄 | `solutions/level1/problem_027` 用精确常量实现两分支；official/shift/负区间 max_abs 0.0 |
| 33 BatchNorm | 输出 1.73 偏差 | 旧候选实现 **training-mode 批量统计**，上游在 eval 模式用 running stats | `solutions/level1/problem_033` 保留 `nn.BatchNorm2d` 状态、kernel 做 eval 归一化；max_abs 0.0 |

## 3. 静态体检（AST，100 题）

| 项 | 结果 |
|---|---|
| 实现类型 | 65 `musa_extension`（自定义 kernel）+ 35 `library_dispatch`（`nn.*` 库路径） |
| 形状硬编码 | 3（题 1、3、4：固定 4096 / 固定 batch 维度 / `size(1)==1`） |
| contiguous 要求 | 88（官方输入连续，故不影响） |
| 无 launch 错误检查 | 66（`musaGetLastError` 缺失） |
| dtype guard | 均未显式声明；仅 float32 假定 |
| int32 索引 | 仅 40、98 用 `int` 存 numel，均 < 2³¹，无溢出；题 45（numel 4.29e9）用 64 位索引 |
| dtype 一致性 | shift/seed1 全量 **0** 个 dtype 不匹配 |

## 4. 平台缺口

| 缺口 | 影响 | 状态 |
|---|---|---|
| `torch.selu` 正区间漏乘 `scale` | 题 27 | 已被 `solutions/` 绕过；建议上游登记 |
| `aten::mish.out` 未注册 | L2 8 题（R299） | 未修 |
| `aten::_transformer_encoder_layer_fwd` 未注册 | L3 32 | 未修 |
| `einops` 缺依赖 | L3 48/49 | 未修 |

## 5. 复现

```bash
export KB_EVAL_REPO=/root/MUSA_Operator_Compliance
PYTHONPATH=$KB_EVAL_REPO/src PYTHONDONTWRITEBYTECODE=1 \
  /root/miniconda3/envs/musa-phase25-musa/bin/python -B \
  $KB_EVAL_REPO/KernelBench/musa/tools/verify_candidate.py \
  --level 1 --from 1 --to 100 \
  --out /root/MUSA_Operator_Eval_Private/evidence/kb_musa_v2/candidates/l1 \
  --snapshot musa-5f9d7b9dd1233a68 --trials 0
```

`verification/status.json` 由 `tools/build_manifest.py` 从私有 evidence 派生；`by_slot` 为每 (level, problem_id)
的最新记录（27/33 为 solutions 的 pass），`records` 保留旧参考的 mismatch 记录。
