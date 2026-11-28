# L2 MUSA 化（最终态，2026-11-27）

> 100/100 题产物均为 `hybrid_kernel_library`：conv/linear/pool/bmm 等重算子走库 plumbing，
> 其余算子（softmax / reduce / logsumexp / Batch·Group·Instance Norm / 广播 binary /
> scale / 融合 unary）全部由自定义 MUSA kernel 完成。
> 证据：`evidence/kb_musa_v2/solutions/l2_ops_v2`（100 条 official）+ `kb_musa_audit/l2_seed1_final`（100 条 seed1）。
> 绑定：device `gpu-05dad6a9ba800a3c` / snapshot `musa-5f9d7b9dd1233a68`。

## 1. 最终状态

| 项 | 值 |
|---|---|
| 题数 | 100（`level2/problem_001..100`） |
| arm | `ops_v2` ×100（`level2/arms.json`） |
| 实现类型 | `hybrid_kernel_library` ×100 |
| official 验证 | **100/100 pass** |
| seed1 复核 | **100/100 pass** |
| 静态核验 | 语法 0 错、CUDA 路径 0、launch 检查 0 缺、dtype 守卫 0 缺、越界检查 0 缺 |
| `verification/status.json` | 402 条记录 / 200 题位 / 200 pass |

## 2. 通用算子库（`tools/kb_ops_lib.py`，按题裁剪）

`HEADER + BLOCKS` 结构：生成器只把**实际用到的** block 编译进产物（每题 1–5 个 kernel）。

| block | 内容 |
|---|---|
| `kb_unary` | relu/sigmoid/tanh/gelu/mish/hardswish/silu/clamp/leaky/softplus/exp/log/sqrt/abs/neg |
| `kb_scale` | `x*m+a` |
| `kb_binary` | add/sub/mul/div/min/max；**按索引重算广播地址**（不再展开全尺寸临时张量）；设备不一致自动对齐 |
| `kb_softmax` | 任意 dim |
| `kb_reduce` | sum/mean/min/max + 任意连续 dim + keepdim |
| `kb_logsumexp` | 任意 dim，数值稳定 |
| `kb_batch_norm` | eval（running stats + affine + eps） |
| `kb_group_norm` | 任意 groups + affine + eps |
| `kb_instance_norm` | affine 可选（None 安全） |

每个 wrapper 均带 `float32` 守卫；每次 kernel 启动后调用 `musaGetLastError` 并抛错。

## 3. 本轮修复顺序执行记录

| # | 修复 | 结果 |
|---|---|---|
| 1 | launch 错误检查 | op 库 9 个 wrapper + fused 模板均加 `musaGetLastError` 检查；100/100 产物含检查 |
| 2 | 残余库 elementwise/归约 kernel 化 | 100 题全部用 op 生成器重建；softmax/reduce/lse/norm/binary/scale/unary 均走 kernel |
| 3 | 广播临时张量 | `kb_binary` 改为 shape+stride 索引内核，无 `broadcast_tensors(...).contiguous()` 全尺寸展开 |
| 4 | 题 31 上游 CPU 标量 | `kb_binary` 自动对齐设备；同时题 31 由 op 版本重建 |
| 5 | ops 库按题裁剪 | BLOCKS 按实际调用裁剪，产物 kernel 数 1–5 |
| + | 审计发现的 dtype 守卫缺口 | 全部 wrapper 补 `kFloat32` 检查 |
| + | 题 100 `clamp(min=...)` 缺省上限 | 生成器改为 `float('inf')` |

## 4. 复核命令

```bash
# 静态
python3 /tmp/audit_l2_products.py
# official
PYTHONDONTWRITEBYTECODE=1 python3 -B .../verify_candidate.py --level 2 --from 1 --to 100 \
  --candidate-root .../solutions/l2_ops_v2 --out .../evidence/kb_musa_v2/solutions/l2_ops_v2 \
  --snapshot musa-5f9d7b9dd1233a68 --trials 0
# seed1
PYTHONDONTWRITEBYTECODE=1 python3 -B .../verify_candidate.py --level 2 --from 1 --to 100 --seed 1 \
  --candidate-root /root/KernelBench-MUSA-Kernels/level2 \
  --out .../evidence/kb_musa_audit/l2_seed1_final --snapshot musa-5f9d7b9dd1233a68 --trials 0
```
