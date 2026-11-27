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
        out[i] = (0.5f * (X) * (1.0f + erff((X) * 0.70710678118f)));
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
    name="kb_l2_p019_ew0",
    cpp_sources=_KB_EW_SRC_0,
    functions=["kb_ew"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Model that performs a transposed convolution, applies GELU, and normalizes with GroupNorm.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, groups, num_groups):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride)
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)

    def forward(self, x):
        x = self.conv_transpose(x)
        x = _KB_EW_EXT_0.kb_ew(x)
        _KB_EW_COUNTS["n"] += 1
        x = self.group_norm(x)
        return x

batch_size   = 128  
in_channels  = 64  
out_channels = 64  
height = width = 256  
kernel_size  = 3
stride       = 1
groups = 8
num_groups = 8

def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, groups, num_groups]
