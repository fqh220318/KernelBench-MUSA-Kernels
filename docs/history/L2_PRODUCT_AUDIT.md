# L2 100 题产物核验报告（2026-11-27）

- 范围：`KernelBench-MUSA-Kernels/level2/problem_001..100/model_new.py`（main @ `1a6e0dc`）
- 方法：静态扫描（语法/AST/模式匹配）+ 目标设备运行（official 已验 + 独立种子 seed=1 复跑）
- 证据：`/tmp/l2_products_audit.json`（静态）、`evidence/kb_musa_audit/l2_seed1`（100 条运行记录）
- 环境：MTT S4000 / snapshot `musa-5f9d7b9dd1233a68`；`candidate_correctness_pass` ≠ `ported_verified`

## 1. 核验结论

| # | 核验项 | 结论 | 证据 |
|---|---|---|---|
| 1 | 代码编写语法错误 | **0**（100/100 `compile()` 通过） | 静态扫描 `syntax_bad=[]` |
| 2 | 编译不报错但运行时出错 | **0**（official 100/100 + seed1 100/100 全部 pass，0 blocked） | `kb_musa_v2/solutions/*` 与 `kb_musa_audit/l2_seed1` |
| 3 | 调用 CUDA 路径 | **0 命中**（16 类模式：`torch.cuda`/`.cuda(`/`cudaMalloc`/`cublas`/`cudnn`/`nvcc`/`CUDAExtension`/`cuda_runtime.h` 等） | 静态扫描 `cuda_hits={}` |
| 4 | 其他 Kernel 撰写问题 | 1 项系统性 + 若干设计性（见 §4） | 静态模式统计 |

补充：全部 100 个候选均使用 `kernelbench.musa_extension.load_inline`（`no_musa_loader=[]`）、
kernel 源码含 `musa_runtime.h`（`missing_musa_runtime=[]`）、forward 实际调用自定义 kernel
（`no_forward_kernel=[]`）；`dtype_match` 全部 True（0 失配）。

## 2. 运行期复核（第 2 类）

- official（题面 `get_inputs`，seed 0）：100/100 `candidate_correctness_pass`。
- seed=1（独立随机输入，同一 device/snapshot）：**100/100 pass**，0 blocked、0 mismatch。
- 每次运行均完成“导入 → 编译（缓存命中）→ CPU 参考 → MUSA 执行 → 逐元素对拍”；无异常栈。
- 结论：未发现“编译通过但运行时报错”的产物。

## 3. CUDA 路径扫描（第 3 类）

扫描模式：`torch.cuda`、`.cuda(`、`cudaMalloc/cudaMemcpy/cudaFree`、`cudaGetLastError`、
`cudaStream/cudaEvent`、`cublas/cudnn`、`nvcc`、`CUDAExtension`、`cuda_runtime.h`、
`device="cuda"`、`cuda:0`、`torch.backends.cuda`、`__CUDA_ARCH__`、`__shfl`、`atomicAdd`。
**100 个产物 0 命中**；扩展加载统一走 `kernelbench.musa_extension`（mcc/MUSAExtension），
kernel 源码统一 `#include <musa_runtime.h>`。

## 4. 其他 Kernel 撰写问题（第 4 类）

| 项 | 结果 | 说明 |
|---|---|---|
| launch 错误检查 | **缺失 100/100** | 所有 kernel 启动后未调用 `musaGetLastError`；当前正确性由输出对拍兜底，静默 launch 失败会在对拍阶段暴露，但诊断信息弱 |
| 越界保护 | 0 缺失 | 全部 kernel 有 `if (i/idx < n)` 或等效保护 |
| int32 索引 | 0 使用 | 统一 `long long` / `int64_t`；grid 用 `unsigned int`，最大 n≈4.3e9 时 grid≈1.7e7，安全 |
| float32 守卫 | 0 缺失 | 自定义 kernel 均有 `kFloat32` 检查 |
| 连续内存守卫 | 22 题无显式 `is_contiguous` | 这 22 题为 ops 库实现，C++ wrapper 内部统一 `.contiguous()`，语义安全 |
| 库重算子 | 全部保留 | conv 33 / convTranspose 30 / pool 若干 / linear·gemm·matmul 若干 / norm 若干；属设计选择（plumbing），MUSA 库路径 |
| 残余库 elementwise/归约 | 约 30 题 | `torch.clamp/sum/mean/softmax/min/max/logsumexp` 仍以库调用存在（MUSA 支持、已验证），未 kernel 化 |
| 广播临时张量 | 1 处风险 | `kb_binary` 用 `broadcast_tensors(...).contiguous()` 展开到全尺寸；大张量上峰值内存约 3×，当前设备通过 |
| 上游 CPU 标量 | 1 题（31） | `torch.min(x, torch.tensor(self.constant_value))` 无 device（继承上游写法）；CPU 0 维标量被 PyTorch 特殊处理，seed1 仍通过，但可移植性偏弱 |
| kernel 数量 | 1 个 kernel×66 题；2×11；3×1；11×22（ops 库整包） | ops 库每题嵌入完整库源码，编译体积偏大 |

## 5. 建议（按优先级）

1. **P2**：在 kernel 启动后补 `musaGetLastError` 检查（op 库 wrapper 一处、fused 模板一处），
   使静默 launch 失败可定位；不影响当前已验证的正确性。
2. **P3**：把残余库 elementwise/归约逐步 kernel 化（约 30 题），保持"每题自定义 kernel 覆盖"口径一致。
3. **P3**：`kb_binary` 改为按索引重算广播地址，避免全尺寸临时张量；大形状下更稳。
4. **P3**：题 31 的上游 `torch.tensor(...)` 补 `device=`（或标注为上游写法）。
5. **P3**：ops 库按题裁剪源码（只编译用到的 kernel），降低编译时间。

## 6. 复现

```bash
# 静态扫描
python3 /tmp/audit_l2_products.py > /tmp/l2_products_audit.json
python3 /tmp/audit_l2_ast.py
# 运行期复核（独立种子）
PYTHONDONTWRITEBYTECODE=1 python3 -B .../verify_candidate.py --level 2 --from 1 --to 100 \
  --seed 1 --candidate-root /root/KernelBench-MUSA-Kernels/level2 \
  --out .../evidence/kb_musa_audit/l2_seed1 --snapshot musa-5f9d7b9dd1233a68 --trials 0
```
