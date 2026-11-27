# L3 MUSA 化交付（2026-11-27，修复后最终态）

> 范围：KernelBench L3 官方全量 **50 题**（L1/L2 各 100，L3 为 50）。
> 交付 **100 个产物** = 50 题 × 2 arm：`level3/`（kernel/port 版）+
> `solutions/l3_library/`（库基线版）。

## 1. arm 分布（按运行期是否真正调用自定义 kernel 划分）

| arm | 位置 | 题数 | 说明 |
|---|---|---:|---|
| `kernel` | `level3/` | **39** | 运行期 ≥1 次自定义 kernel 调用（`kb_unary`/`kb_batch_norm`/`kb_softmax`） |
| `port` | `level3/` | 9 | 忠实移植；模型只含纯 conv/cat 或 LSTM/GRU 库内激活，无 Python 层可 kernel 化算子 |
| `port_same_device` | `level3/` | 2（48/49） | 数值不稳定（输出 ~1e20），CPU 参考不可比；MUSA 同设备参考 0.0 |
| `library` | `solutions/l3_library/` | 50 | 纯库派发基线（48 标准 + 2 同设备） |

`kernel` 覆盖方式：

- **模块替换**（构造后递归）：`nn.ReLU/ReLU6/GELU/Tanh/Sigmoid/LeakyReLU/Hardswish/SiLU` → `kb_unary`；
  `nn.BatchNorm1d/2d/3d` → `kb_batch_norm`（eval）。
- **内联重写**（AST）：`F.relu/gelu/silu/tanh/sigmoid/softmax` 与 `torch.softmax` → `_KB.kb_unary/kb_softmax`；
  覆盖 4、7、15、16、22、23、25、26、43、44、46、47、50 等。
- **注意力**：`nn.MultiheadAttention` → `_SlowMHA`（复用原权重，标准缩放 softmax；kernel 版 softmax 走
  `kb_softmax`），同时规避 `aten::_native_multi_head_attention`；
  `nn.TransformerEncoderLayer` 置 `activation_relu_or_gelu=0` 规避 `aten::_transformer_encoder_layer_fwd`。
- conv/linear/pool/LSTM/GRU 等重算子保留库 plumbing。

## 2. 验证结果

| 项 | 结果 |
|---|---|
| kernel arm（50） | 48/50 CPU 参考 pass；48/49 同设备 parity 0.0 |
| library arm（50） | 48/50 CPU 参考 pass；48/49 同设备 parity 0.0 |
| seed1 复核 | kernel 48/50、library 48/50（48/49 数值不稳定仍不可比，由同设备 parity 覆盖）；证据 `kb_musa_audit/l3_seed1`、`l3_seed1_lib` |
| 静态审计 | 语法 0 错、CUDA 路径 0、launch/dtype/bounds 检查齐全 |
| 运行期 smoke | 100/100 无异常 |

## 3. 平台缺口处理

- `aten::_transformer_encoder_layer_fwd`（MUSA 无 kernel）→ 慢路径；
- `aten::_native_multi_head_attention`（MUSA 无 kernel）→ `_SlowMHA`；
- 48/49（Mamba2）数值不稳定 → 同设备参考（`kind=same_device_parity`，记录单列，
  `verification/status.json` 增加 `same_device_pass` 计数）。

## 4. 清单

- `level3/problem_001..050/model_new.py` + `level3/arms.json`（逐题 arm/sha/证据/备注）
- `solutions/l3_library/problem_001..050/model_new.py`
- `MANIFEST.json`：252 kernels（L1 100 + L2 100 + L3 50 + solutions 2）；
  L3 provenance：`kb_l3_port_kernel`×39、`kb_l3_port_port`×9、`kb_l3_port_port_same_device`×2
- `verification/status.json`：506 条记录 / 250 题位 / 248 pass + 2 `same_device_parity_pass`
- `tools/gen_l3.py`（AST 重写 + MHA/Transformer 规避 + 按需 kernel block）、`tools/update_arms_l3.py`、
  `tools/same_device_check.py`

## 5. 复现

```bash
# 生成
python3 tools/gen_l3.py --out-root .../solutions/l3
python3 tools/gen_l3.py --variant library --out-root .../solutions/l3_library
# 验证（kernel / library）
PYTHONDONTWRITEBYTECODE=1 python3 -B .../verify_candidate.py --level 3 --from 1 --to 50 \
  --candidate-root .../solutions/l3 --out .../evidence/kb_musa_v2/solutions/l3 \
  --snapshot musa-5f9d7b9dd1233a68 --trials 0
# 48/49 同设备
L3_CAND=.../solutions/l3 python3 -B tools/same_device_check.py 48,49
```
