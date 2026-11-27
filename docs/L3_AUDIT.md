# L3 MUSA 化交付（2026-11-27）

> 范围：KernelBench L3 全量 **50 题**（L1/L2 各 100，L3 为 50）。
> 交付 **100 个产物** = 50 题 × 2 arm：`kernel`（自定义 MUSA kernel 版，`level3/`）
> + `library`（库派发基线，`solutions/l3_library/`）。
> 证据：`evidence/kb_musa_v2/solutions/{l3,l3_library}`、`evidence/kb_musa_audit/l3_same_device`。
> 绑定：device `gpu-05dad6a9ba800a3c` / snapshot `musa-5f9d7b9dd1233a68`。

## 1. 结果

| arm | 位置 | 题数 | CPU 参考通过 | 同设备参考通过 |
|---|---|---:|---:|---:|
| `kernel` | `level3/problem_001..050` | 50 | 48 | 2（题 48/49） |
| `library` | `solutions/l3_library/problem_001..050` | 50 | 48 | 2（题 48/49） |
| **合计** | | **100** | 96 | 4 |

- 题 48（Mamba2ReturnY）、49（Mamba2ReturnFinalState）输出量级 ~1e20（随机 `A` 的
  `exp` 累积），CPU 与 MUSA 的微小实现差异会被放大到不可比；因此按 KernelBench
  同设备语义，用 **MUSA 上的参考 Model vs 候选 ModelNew** 复核，`max_abs_diff = 0.0`
  （记录标记 `kind=same_device_parity`）。
- 其余 48 题按标准流程：CPU fp32 参考、atol=rtol=1e-2、官方输入、目标设备。

## 2. 实现方式（kernel arm）

- **全模型移植**：完整复制上游模型代码（所有类），`Model`→`ModelNew`，其余结构与初始化不变。
- **算子替换**（构造完成后递归打补丁）：
  - `nn.ReLU/ReLU6/GELU/Tanh/Sigmoid/LeakyReLU/Hardswish/SiLU` → `_KBUnary`（`kb_unary` kernel）；
  - `nn.BatchNorm1d/2d/3d`（affine=True）→ `_KBBatchNorm`（`kb_batch_norm` kernel，eval 语义）；
  - conv/linear/pool/LSTM/GRU/attention 等重算子保留库派发（plumbing）。
- **平台快路径规避**：
  - `nn.TransformerEncoderLayer` 的 `aten::_transformer_encoder_layer_fwd`（MUSA 无 kernel）
    → 置 `activation_relu_or_gelu=0` 走参考慢路径；
  - `nn.MultiheadAttention` 的 `aten::_native_multi_head_attention`（MUSA 无 kernel）
    → 用等价的 Python `_SlowMHA`（同一 `in_proj_weight/out_proj`，标准缩放 softmax）替换。
- 产物扩展（`kb_unary` + `kb_batch_norm`）每次编译约 15–30 s，缓存复用。

## 3. 验证命令

```bash
# kernel arm
PYTHONDONTWRITEBYTECODE=1 python3 -B .../verify_candidate.py --level 3 --from 1 --to 50 \
  --candidate-root .../solutions/l3 --out .../evidence/kb_musa_v2/solutions/l3 \
  --snapshot musa-5f9d7b9dd1233a68 --trials 0
# library arm
PYTHONDONTWRITEBYTECODE=1 python3 -B .../verify_candidate.py --level 3 --from 1 --to 50 \
  --candidate-root .../solutions/l3_library --out .../evidence/kb_musa_v2/solutions/l3_library \
  --snapshot musa-5f9d7b9dd1233a68 --trials 0
# 题 48/49 同设备参考（两者各 2 条）
L3_CAND=.../solutions/l3 python3 -B .../same_device_check.py 48,49
L3_CAND=.../solutions/l3_library python3 -B .../same_device_check.py 48,49
```

## 4. 产物

- `level3/problem_001..050/model_new.py` + `level3/arms.json`（每题 kernel/library 两 arm 的 sha 与证据路径）
- `solutions/l3_library/problem_001..050/model_new.py`
- `MANIFEST.json`：252 个 kernel 条目（L1 100 + L2 100 + L3 50 + solutions 2）；
  L3 provenance = `kb_l3_port_kernel` ×48 / `kb_l3_port_kernel_same_device` ×2；
  implementation_kind = `hybrid_kernel_library` ×50。
- `verification/status.json`：502 条记录 / 250 题位 / 248 pass（2 条同设备复核记录单列）。
