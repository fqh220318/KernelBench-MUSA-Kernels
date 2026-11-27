from kernelbench.musa_extension import load_inline
_KB_EW_COUNTS = {"n": 0}

import torch
import torch.nn as nn

_KB_EW_SRC_0 = r"""
#include <torch/extension.h>
#include <musa_runtime.h>

__global__ void kb_ew_kernel(const float* x, float* out, long long n, float p0, float p1) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float X = x[i];
        out[i] = fminf(fmaxf((X), p0), p1);
    }
}

torch::Tensor kb_ew(torch::Tensor x, double p0, double p1) {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "kb_ew: float32 required");
    TORCH_CHECK(x.is_contiguous(), "kb_ew: contiguous required");
    auto out = torch::empty_like(x);
    long long n = (long long)x.numel();
    const int block = 256;
    long long grid = (n + block - 1) / block;
    kb_ew_kernel<<<(unsigned int)grid, block>>>(x.data_ptr<float>(), out.data_ptr<float>(), n, (float)p0, (float)p1);
    return out;
}
"""

_KB_EW_EXT_0 = load_inline(
    name="kb_l2_p030_ew0",
    cpp_sources=_KB_EW_SRC_0,
    functions=["kb_ew"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Simple model that performs a GEMM, applies Group Normalization, and then HardTanh.
    """
    def __init__(self, in_features, out_features, num_groups, hardtanh_min, hardtanh_max):
        super(ModelNew, self).__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.hardtanh = nn.Hardtanh(min_val=hardtanh_min, max_val=hardtanh_max)

    def forward(self, x):
        """
        Args:
        x (torch.Tensor): Input tensor of shape (batch_size, in_features).
        Returns:
        torch.Tensor: Output tensor of shape (batch_size, out_features).
        """
        x = self.gemm(x)
        x = self.group_norm(x)
        x = _KB_EW_EXT_0.kb_ew(x, self.hardtanh.min_val, self.hardtanh.max_val)
        _KB_EW_COUNTS["n"] += 1
        return x

batch_size = 1024
in_features = 8192
out_features = 8192
num_groups = 16
hardtanh_min = -2.0
hardtanh_max = 2.0

def get_inputs():
    return [torch.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, num_groups, hardtanh_min, hardtanh_max]
