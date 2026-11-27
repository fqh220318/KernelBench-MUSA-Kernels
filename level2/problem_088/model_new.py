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
        out[i] = ((X) / (1.0f + expf(-(X))));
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
    name="kb_l2_p088_ew0",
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
        out[i] = ((X) / (1.0f + expf(-(X))));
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
    name="kb_l2_p088_ew1",
    cpp_sources=_KB_EW_SRC_1,
    functions=["kb_ew"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Model that performs a GEMM, GroupNorm, Swish, Multiply, and Swish operations.
    """
    def __init__(self, in_features, out_features, num_groups, multiply_weight_shape):
        super(ModelNew, self).__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.multiply_weight = nn.Parameter(torch.randn(multiply_weight_shape)) 

        # (batch_size, in_features) -> (batch_size, out_features)
    def forward(self, x):
        x = self.gemm(x)
        x = self.group_norm(x)
        x = _KB_EW_EXT_0.kb_ew(x)
        _KB_EW_COUNTS["n"] += 1
        x = x * self.multiply_weight
        x = _KB_EW_EXT_1.kb_ew(x)
        _KB_EW_COUNTS["n"] += 1
        return x

batch_size = 1024
in_features = 8192
out_features = 8192
num_groups = 256
multiply_weight_shape = (out_features,)

def get_inputs():
    return [torch.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, num_groups, multiply_weight_shape]
