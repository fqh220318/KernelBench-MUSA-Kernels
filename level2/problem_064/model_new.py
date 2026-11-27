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
        out[i] = (0.5f * ((0.5f * (((((X) > 0.0f ? (X) : (X) * p0)) > 0.0f ? (((X) > 0.0f ? (X) : (X) * p0)) : (((X) > 0.0f ? (X) : (X) * p0)) * p1)) * (1.0f + erff((((((X) > 0.0f ? (X) : (X) * p0)) > 0.0f ? (((X) > 0.0f ? (X) : (X) * p0)) : (((X) > 0.0f ? (X) : (X) * p0)) * p1)) * 0.70710678118f)))) * (1.0f + erff(((0.5f * (((((X) > 0.0f ? (X) : (X) * p0)) > 0.0f ? (((X) > 0.0f ? (X) : (X) * p0)) : (((X) > 0.0f ? (X) : (X) * p0)) * p1)) * (1.0f + erff((((((X) > 0.0f ? (X) : (X) * p0)) > 0.0f ? (((X) > 0.0f ? (X) : (X) * p0)) : (((X) > 0.0f ? (X) : (X) * p0)) * p1)) * 0.70710678118f)))) * 0.70710678118f)));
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
    name="kb_l2_p064_ew0",
    cpp_sources=_KB_EW_SRC_0,
    functions=["kb_ew"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Model that performs a matrix multiplication (Gemm), followed by LogSumExp, LeakyReLU, 
    LeakyReLU, GELU, and GELU activations.
    """
    def __init__(self, in_features, out_features, bias=True):
        super(ModelNew, self).__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

        # Gemm
    def forward(self, x):
        x = self.linear(x)
        x = torch.logsumexp(x, dim=1, keepdim=True)
        x = _KB_EW_EXT_0.kb_ew(x, 0.01, 0.01)
        _KB_EW_COUNTS["n"] += 1
        return x

batch_size = 1024
in_features = 8192
out_features = 8192

def get_inputs():
    return [torch.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features]
