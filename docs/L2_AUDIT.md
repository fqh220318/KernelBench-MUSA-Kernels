# L2 第一轮 MUSA 化与复核（2026-11-26/27）

> 范围：KernelBench L2 **100 题**（`level2/`）。
> 证据：私有评测仓 `evidence/kb_musa_v2/solutions/l2/`（A 库基线）与 `.../l2_fused/`（B 救援 arm）。
> 绑定：device `gpu-05dad6a9ba800a3c` / snapshot `musa-5f9d7b9dd1233a68`；`candidate_correctness_pass` ≠ `ported_verified`；无性能结论。

## 1. 结果

| arm | 实现方式 | 题数 | pass | 备注 |
|---|---|---:|---:|---|
| `library`（A 基线） | `library_dispatch`（torch_musa 库路径，无自定义 kernel） | 22 | 22 | 纯 conv/norm/pool/归约/softmax 链，无可融合 elementwise |
| `kernel`（升级） | 库 heavy op + 融合 elementwise MUSA kernel | 70 | **70** | `kernel_invocations > 0` 全部记录 |
| `rescue`（mish 救援） | 库 heavy op + 融合 kernel（含 mish） | 8 | **8** | 绕过 `aten::mish.out` 缺口 |
| **合计** | | **100** | **100** | 0 失败 |

- 8 题的平台缺口 `aten::mish.out`（题 4、16、22、29、35、47、87、94）由 `rescue` arm 的自定义 kernel 绕过（max_abs 1e-7～6e-5）。
- 70 题由 `kernel` arm 升级为"库 heavy op + 融合 elementwise kernel"，全部 pass 且记录 `kernel_invocations>=1`（证明 kernel 真被调用，非静默回退）。
- 22 题保持库派发：其 forward 只有 conv/norm/pool/softmax/归约，或含张量常量（bias/残差）与跨维归约，生成器没有可安全融合的一元/标量链。
- 生成器修复两处：题 83（整文件复制保留模块级常量）；题 90（`leaky_relu(negative_slope=0.2)` 关键字参数此前被忽略为 0.01 → 修复后 pass）。

## 2. 复核结论（第一轮后）

| 项 | 结论 |
|---|---|
| 可运行性 | 100/100 在目标 MUSA 设备上可执行（A 或 B） |
| 正确性（官方输入） | 100/100 与 CPU fp32 参考一致（atol=rtol=1e-2） |
| 平台缺口 | `aten::mish.out` 缺失——已用自定义 kernel 绕过，不是修好后端 |
| 实现类型 | 22 library_dispatch + 78 hybrid_kernel_library（含 8 rescue） |
| 跳过/失败 | 0 个最终未解决；A arm 的 8 个 blocked 已由 B arm 覆盖 |
| 证据绑定 | 每题为一条 JSON（problem/candidate/runner sha、device、snapshot、seed、tolerance、result） |

**诚实边界**：本轮 A 的 92 题是"库派发移植"（跑在 MUSA 上，但没有自定义 kernel），不是 kernel 改写；B 的 8 题是"库 + 自定义 elementwise kernel"的混合实现。二者都只证明候选正确性，不证明性能或 `ported_verified`。

## 3. 已知限制 / 待办

- **生成器覆盖**：只融合连续的一元/标量 elementwise 链；含张量常量（bias、残差）的链保留库调用。因此 92 题的 elementwise 部分未 kernel 化。
- **未做输入扰动复核**：L1 做过 shift/seed1；L2 本轮仅官方输入，建议下一轮补 seed1 复跑（尤其 conv/pool/norm 边界）。
- **依赖 torch_musa 覆盖**：A arm 的正确性依赖库算子实现；不同 device/snapshot 需重测。
- **下一批**：按算子族把 92 个 library 端口逐步 kernel 化（优先 conv+elementwise、gemm+elementwise），并补 L2 输入扰动审计。

## 4. 复现

```bash
# A：生成 + 验证
python3 /tmp/gen_l2_candidates.py --strategy library
... verify_candidate.py --level 2 --from 1 --to 100 \
    --candidate-root KernelBench/musa/solutions/l2 --out .../kb_musa_v2/solutions/l2

# B：仅对 A 失败题
python3 /tmp/gen_l2_candidates.py --ids 4,16,22,29,35,47,87,94 --strategy auto \
    --out-root KernelBench/musa/solutions/l2_fused
... verify_candidate.py --level 2 --ids 4,16,22,29,35,47,87,94 \
    --candidate-root KernelBench/musa/solutions/l2_fused --out .../kb_musa_v2/solutions/l2_fused
```

`verification/status.json` 的 `by_slot` 对 L2 每题取最新记录：8 个救援题为 fused 记录，其余 92 题为库记录；`records` 同时保留 A 的 8 条 blocked 历史。
