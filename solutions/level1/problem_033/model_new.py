import torch
import torch.nn as nn
from kernelbench.musa_extension import load_inline

# KB-MUSA solution tree (RW-07).  Fixes the semantic defect found on 2026-11-26:
# the legacy level1_musa/problem_33 candidate computes *training-mode* batch
# statistics, while KernelBench evaluates the upstream Model in eval() mode, where
# BatchNorm2d uses running_mean/running_var (fresh init: mean 0, var 1, weight 1,
# bias 0).  This candidate keeps a real nn.BatchNorm2d only as a parameter/state
# holder (same-seed init matches the reference model) and applies eval-mode
# normalisation in a MUSA kernel.
bn_source = r"""
#include <torch/extension.h>
#include <musa_runtime.h>

__global__ void bn2d_eval_kernel(
    const float* x,
    const float* mean,
    const float* var,
    const float* weight,
    const float* bias,
    float* out,
    long long total,
    long long channel_stride,
    long long channels,
    float eps
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    long long c = (idx / channel_stride) % channels;
    float inv = rsqrtf(var[c] + eps);
    out[idx] = (x[idx] - mean[c]) * inv * weight[c] + bias[c];
}

torch::Tensor batch_norm2d_eval_musa(
    torch::Tensor x,
    torch::Tensor mean,
    torch::Tensor var,
    torch::Tensor weight,
    torch::Tensor bias,
    double eps
) {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(x.dim() == 4, "x must be (N, C, H, W)");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    auto out = torch::empty_like(x);
    long long total = (long long)x.numel();
    long long channels = (long long)x.size(1);
    long long channel_stride = (long long)x.size(2) * (long long)x.size(3);
    const int block_size = 256;
    long long blocks = (total + block_size - 1) / block_size;
    bn2d_eval_kernel<<<(unsigned int)blocks, block_size>>>(
        x.data_ptr<float>(),
        mean.data_ptr<float>(),
        var.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        total, channel_stride, channels, (float)eps);
    return out;
}
"""

bn_ext = load_inline(
    name="kb_solutions_l1_problem33_bn2d_eval",
    cpp_sources=bn_source,
    functions=["batch_norm2d_eval_musa"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, num_features: int) -> None:
        super().__init__()
        # Parameter/state holder only; same-seed init matches the reference model.
        self.bn = nn.BatchNorm2d(num_features)
        self.eps = 1e-5
        self.ext = bn_ext

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ext.batch_norm2d_eval_musa(
            x, self.bn.running_mean, self.bn.running_var, self.bn.weight, self.bn.bias, self.eps
        )
