# L2 MUSA 化最终交付（2026-11-27）

> 范围：KernelBench L2 **100 题**。每题一个 `ModelNew` 候选，全部在目标 MUSA 设备上**验证通过**。
> 证据：私有评测仓 `evidence/kb_musa_v2/solutions/{l2,l2_kernel,l2_fused,l2_ops}`。
> 绑定：device `gpu-05dad6a9ba800a3c` / snapshot `musa-5f9d7b9dd1233a68`。
> `candidate_correctness_pass` ≠ `ported_verified`；无性能结论。

## 1. 最终结果

| arm | 实现 | 题数 | pass | 说明 |
|---|---|---:|---:|---|
| `ops` | 通用 MUSA 算子库（softmax / reduce / logsumexp / batch·group·instance norm / binary / scale / unary） | 22 | **22** | 每题 1–3 个自定义 kernel |
| `kernel` | 库 heavy op + 融合 elementwise kernel | 70 | **70** | 每题 `kernel_invocations >= 1` |
| `rescue` | 融合 kernel（含 mish，绕过 `aten::mish.out`） | 8 | **8** | 每题 `kernel_invocations >= 1` |
| **合计** | | **100** | **100** | 0 失败；`level2/arms.json` 记录每题 arm/sha/evidence |

- 100 个产物**全部含自定义 MUSA kernel**（`implementation_kind = hybrid_kernel_library`）。
- `verification/status.json`：302 条绑定记录 / 200 题位（L1 100 + L2 100）/ 200 pass。

## 2. 通用 MUSA 算子库（`tools/kb_ops_lib.py`）

正确性优先的通用 kernel 集，按题按需编译（`load_inline`）：

| kernel | 覆盖 |
|---|---|
| `kb_unary` | relu / sigmoid / tanh / gelu / mish / hardswish / silu / clamp / leaky / softplus / exp / log / sqrt / abs / neg |
| `kb_scale` | `x*m+a`（缩放、除法、加减标量） |
| `kb_binary` | add / sub / mul / div / min / max，支持 PyTorch 广播 |
| `kb_softmax` | 任意 dim 的 softmax |
| `kb_reduce` | sum / mean / min / max，任意连续 dim 集合 + keepdim |
| `kb_logsumexp` | 任意 dim，数值稳定 |
| `kb_batch_norm` | eval 模式（running stats + affine + eps） |
| `kb_group_norm` | 任意 groups + affine + eps |
| `kb_instance_norm` | affine 可选（None 安全） |

生成器 `tools/gen_l2_ops.py` 基于 AST 做表达式编译：模块调用/张量方法/torch 函数/二元运算统一翻译为
上述 kernel；conv/linear/pool/bmm 等重算子保留库调用（plumbing），其余全部走自定义 kernel。

## 3. 本轮修复的真实缺陷

| 题 | 缺陷 | 修复 |
|---|---|---|
| 83 | `torch.tensor(min_value)` 丢 `device` → 混设备指针，MUSA 上下文损坏（连带 84/89 失败） | 保留原始调用的 kwargs（`device=`） |
| 89 | `torch.max(x, dim=1)[0]` 未翻译 | Subscript 归约识别 → `kb_reduce` |
| 28 | `InstanceNorm2d` 默认 `affine=False`（weight/bias=None） | kernel 支持可选 affine |
| 84/89 | 因 83 的上下文损坏而连带失败 | 83 修复后恢复 |
| 33 等 | 权重一致性与 BN eval 语义 | 复用既有 verify 流程；bn kernel 显式 running stats |

## 4. 复现

```bash
# 生成（22 题 op-kernel 版）
python3 tools/gen_l2_ops.py --ids 6,15,18,20,23,24,26,28,33,37,39,50,52,58,66,68,72,75,78,83,84,89 \
  --out-root <eval>/KernelBench/musa/solutions/l2_ops
# 验证（candidate-root 指向对应 arm）
PYTHONDONTWRITEBYTECODE=1 python3 -B .../verify_candidate.py --level 2 --ids ... \
  --candidate-root .../solutions/l2_ops --out .../evidence/kb_musa_v2/solutions/l2_ops \
  --snapshot musa-5f9d7b9dd1233a68 --trials 0
```

`level2/arms.json` 为每题当前最优候选（rescue > kernel > ops > library），仓库文件与证据
`candidate_sha256` 逐字节一致。
