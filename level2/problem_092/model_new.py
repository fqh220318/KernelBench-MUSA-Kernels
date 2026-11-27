from kernelbench.musa_extension import load_inline
_KB_EW_COUNTS = {"n": 0}

import torch
import torch.nn as nn

_KB_EW_SRC_0 = r"""
#include <torch/extension.h>
#include <musa_runtime.h>

__global__ void kb_ew_kernel(const float* x, float* out, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float X = x[i];
        out[i] = tanhf(X);
    }
}

torch::Tensor kb_ew(torch::Tensor x) {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "kb_ew: float32 required");
    TORCH_CHECK(x.is_contiguous(), "kb_ew: contiguous required");
    auto out = torch::empty_like(x);
    long long n = (long long)x.numel();
    const int block = 256;
    long long grid = (n + block - 1) / block;
    kb_ew_kernel<<<(unsigned int)grid, block>>>(x.data_ptr<float>(), out.data_ptr<float>(), n);
    return out;
}
"""

_KB_EW_EXT_0 = load_inline(
    name="kb_l2_p092_ew0",
    cpp_sources=_KB_EW_SRC_0,
    functions=["kb_ew"],
    verbose=False,
)

_KB_EW_SRC_1 = r"""
#include <torch/extension.h>
#include <musa_runtime.h>

__global__ void kb_ew_kernel(const float* x, float* out, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float X = x[i];
        out[i] = ((X) * fminf(fmaxf((X) + 3.0f, 0.0f), 6.0f) / 6.0f);
    }
}

torch::Tensor kb_ew(torch::Tensor x) {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "kb_ew: float32 required");
    TORCH_CHECK(x.is_contiguous(), "kb_ew: contiguous required");
    auto out = torch::empty_like(x);
    long long n = (long long)x.numel();
    const int block = 256;
    long long grid = (n + block - 1) / block;
    kb_ew_kernel<<<(unsigned int)grid, block>>>(x.data_ptr<float>(), out.data_ptr<float>(), n);
    return out;
}
"""

_KB_EW_EXT_1 = load_inline(
    name="kb_l2_p092_ew1",
    cpp_sources=_KB_EW_SRC_1,
    functions=["kb_ew"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Model that performs a convolution, applies Group Normalization, Tanh, HardSwish, 
    Residual Addition, and LogSumExp.
    """
    def __init__(self, in_channels, out_channels, kernel_size, groups, eps=1e-5):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.group_norm = nn.GroupNorm(groups, out_channels, eps=eps)
        self.tanh = nn.Tanh()
        self.hard_swish = nn.Hardswish()

        # Convolution
    def forward(self, x):
        x_conv = self.conv(x)
        x_norm = self.group_norm(x_conv)
        x_tanh = _KB_EW_EXT_0.kb_ew(x_norm)
        _KB_EW_COUNTS["n"] += 1
        x_hard_swish = _KB_EW_EXT_1.kb_ew(x_tanh)
        _KB_EW_COUNTS["n"] += 1
        x_res = x_conv + x_hard_swish
        x_logsumexp = torch.logsumexp(x_res, dim=1, keepdim=True)
        return x_logsumexp

batch_size = 128
in_channels = 8
out_channels = 64
height, width = 128, 128
kernel_size = 3
groups = 16

def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, groups]
