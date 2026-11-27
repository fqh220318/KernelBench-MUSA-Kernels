# L3 100 题产物核验报告（2026-11-27）

- 范围：`KernelBench-MUSA-Kernels` 的 100 个 L3 产物（`level3/` 50 个 kernel 版 + `solutions/l3_library/` 50 个库基线）。
- 方法：静态扫描（语法/AST/模式）+ 运行期 smoke（逐题导入、构造、MUSA forward、统计自定义 kernel 调用次数）。
- 证据：`/tmp/l3_products_audit.json`（静态）、`/tmp/l3_smoke_audit.json`（运行期）。
- 环境：device `gpu-05dad6a9ba800a3c` / snapshot `musa-5f9d7b9dd1233a68`。

## 1. 核验结论

| # | 核验项 | 结论 | 证据 |
|---|---|---|---|
| 1 | 代码语法错误 | **0**（100/100 `compile()` 通过） | `syntax_bad=[]` |
| 2 | 编译不报错但运行时报错 | **0**（100/100 smoke 运行通过，无异常） | `smoke_ok=100/100` |
| 3 | 调用 CUDA 路径 | **0 命中**（16 类模式） | `cuda_hits=0` |
| 4 | 其他 Kernel 撰写问题 | 1 项实质性 + 若干观察（见 §4） | 静态 + 运行期计数 |

补充：kernel 版 50/50 含 `kernelbench.musa_extension`、`musa_runtime.h`、`musaGetLastError` 检查、
`kFloat32` 守卫、越界保护；每题 2 个 kernel block（`kb_unary` + `kb_batch_norm`）。

## 2. 运行期 smoke（第 2 类）

- 逐题：导入（编译/缓存）→ 构造 `ModelNew` → `get_inputs()` 搬到 MUSA → forward → `torch.musa.synchronize()`。
- 100/100 无异常、无 MUSA 错误；输出 shape 正常。
- 结合已有验证证据：kernel 版 48 题 CPU 参考通过、2 题（48/49）同设备参考通过；库基线 48 + 2。

## 3. CUDA 路径扫描（第 3 类）

`torch.cuda`、`.cuda(`、`cudaMalloc/cudaMemcpy/cudaFree`、`cudaGetLastError/cudaPeekAtLastError`、
`cudaStream/cudaEvent`、`cublas/cudnn`、`nvcc`、`CUDAExtension`、`cuda_runtime.h`、
`device="cuda"`、`cuda:0`、`torch.backends.cuda`、`__CUDA_ARCH__`、`__shfl`、`atomicAdd`：
**100 个产物 0 命中**；扩展统一走 `kernelbench.musa_extension`。

## 4. 其他问题（第 4 类）

### 4.1 实质发现：18/50 kernel 版产物运行期**未调用任何自定义 kernel**

| 项 | 结果 |
|---|---|
| kernel 版有自定义 kernel 调用 | **32/50**（每题 1–256 次） |
| kernel 版 0 次调用 | **18/50**：4、6、7、31、32、35、36、37、38、39、40、41、42、43、44、48、49、50 |

原因：这些模型的激活/归一化发生在 **inline `F.relu`/`F.gelu`/`F.silu`** 或库内部
（LSTM/GRU 门控、Transformer、Mamba2、LeNet/GoogleNet 内联激活），没有可被模块打补丁的
`nn.ReLU/BN` 实例。对它们来说 kernel 版与库基线版**运行路径相同**，不构成"自定义 kernel 证据"。

### 4.2 其余观察

| 项 | 结果 | 说明 |
|---|---|---|
| 48/49 数值不稳定 | 输出 ~1e20 | CPU 与 MUSA 不可比，已按同设备参考复核（0.0），`kind=same_device_parity` |
| `_SlowMHA` 死代码 | 100 个文件均定义 | 仅含 `nn.MultiheadAttention` 的模型（28、32）实际使用；其余仅增加代码体积 |
| transformer 快路径 | 已规避 | `_transformer_encoder_layer_fwd` / `_native_multi_head_attention` 不再触发 |
| launch/dtype/bounds | 全部具备 | kernel 版 50/50 |
| 库基线 | 50/50 运行正常 | 无 kernel，属设计 |

## 5. 建议（按优先级）

1. **P2**：18 个 0 调用产物二选一——(a) 把 arm 如实改为 `library`（与基线同路径），或
   (b) 增加真实 kernel 覆盖：内联 `F.relu/F.gelu/F.silu` 的 6 题（4、6、7、43、44、50）可做 AST 重写；
   LSTM/GRU/Transformer/Mamba2 需自定义门控/注意力 kernel（工作量大）。
2. **P3**：仅在含 `nn.MultiheadAttention` 的产物中定义 `_SlowMHA`，其余剔除。
3. **P3**：48/49 的 `same_device_parity` 记录纳入 `verification/status.json` 的显式状态（当前单列）。
4. **P3**：为 L3 增加 seed1 全量运行期复核（本次 smoke 覆盖"不报错"，未覆盖第二组输入的正确性）。

## 6. 复现

```bash
python3 /tmp/audit_l3_products.py > /tmp/l3_products_audit.json
PYTHONPATH=src python3 -B /tmp/smoke_l3.py   # 逐题导入/构造/forward + kernel 计数
```
