import torch
import torch.nn as nn
from kernelbench.musa_extension import load_inline

# KB-MUSA solution tree (RW-07).  Fixes the platform gap found on 2026-11-26:
# MUSA's built-in torch.selu returns x (not scale*x) for x > 0, so the legacy
# reference in KernelBench/level1_musa/problem_27 reproduces that defect.  This
# candidate implements the PyTorch semantics directly in a MUSA kernel.
selu_source = r"""
#include <torch/extension.h>
#include <musa_runtime.h>
#include <cmath>

__global__ void selu_kernel(const float* x, float* out, long long size) {
    // Exact PyTorch constants: scale = 1.0507009873554805, alpha = 1.6732632423543772
    const float scale = 1.0507009873554805f;
    const float alpha = 1.6732632423543772f;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = x[idx];
        out[idx] = val > 0.0f ? scale * val
                              : scale * alpha * (expf(val) - 1.0f);
    }
}

torch::Tensor selu_musa(torch::Tensor x) {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    auto out = torch::empty_like(x);
    long long size = (long long)x.numel();
    const int block_size = 256;
    long long num_blocks = (size + block_size - 1) / block_size;
    selu_kernel<<<(unsigned int)num_blocks, block_size>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), size);
    return out;
}
"""

selu_ext = load_inline(
    name="kb_solutions_l1_problem27_selu",
    cpp_sources=selu_source,
    functions=["selu_musa"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.selu_ext = selu_ext

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.selu_ext.selu_musa(x)
