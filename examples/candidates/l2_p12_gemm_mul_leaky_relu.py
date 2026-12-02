"""L2/P12 fused Gemm, multiplier, and LeakyReLU MUSA candidate."""
import torch
import torch.nn as nn

MUSA_CPP_SRC = r"""
#include <torch/extension.h>

torch::Tensor gemm_mul_leaky_relu(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    double multiplier,
    double negative_slope);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("gemm_mul_leaky_relu", &gemm_mul_leaky_relu,
               "Gemm + multiply + LeakyReLU on MUSA");
}
"""

MUSA_DEVICE_SRC = r"""
#include <torch/extension.h>
#include <musa_runtime.h>
#include <torch_musa/csrc/core/MUSAStream.h>
#include <algorithm>
#include <cstdint>

__global__ void scale_leaky_kernel(
    float* output, uint64_t count, float multiplier, float negative_slope) {
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t step = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (; index < count; index += step) {
        const float value = output[index] * multiplier;
        output[index] = value >= 0.0f ? value : value * negative_slope;
    }
}

torch::Tensor gemm_mul_leaky_relu(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    double multiplier,
    double negative_slope) {
    TORCH_CHECK(input.dim() == 2, "input must be 2D");
    TORCH_CHECK(weight.dim() == 2, "weight must be 2D");
    TORCH_CHECK(bias.dim() == 1, "bias must be 1D");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "input must be float32");
    TORCH_CHECK(weight.scalar_type() == torch::kFloat32, "weight must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(weight.is_contiguous(), "weight must be contiguous");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(input.size(1) == weight.size(1), "input and weight dimensions disagree");
    TORCH_CHECK(weight.size(0) == bias.size(0), "weight and bias dimensions disagree");

    // Use the vendor GEMM for the matrix product, then fuse the pointwise tail
    // into a single custom MUSA kernel. The result is still produced by this
    // custom extension and uses the caller's current stream.
    auto output = torch::addmm(bias, input, weight.t());
    const uint64_t count = static_cast<uint64_t>(output.numel());
    if (count == 0) {
        return output;
    }
    constexpr int threads = 256;
    const uint64_t required = (count + threads - 1) / threads;
    const int blocks = static_cast<int>(std::min<uint64_t>(required, 65535));
    auto stream = c10::musa::getCurrentMUSAStream().stream();
    scale_leaky_kernel<<<blocks, threads, 0, stream>>>(
        output.data_ptr<float>(), count, static_cast<float>(multiplier),
        static_cast<float>(negative_slope));
    return output;
}
"""

MUSA_FUNCTIONS = ["gemm_mul_leaky_relu"]


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, multiplier, negative_slope):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.multiplier = multiplier
        self.negative_slope = negative_slope

    def forward(self, x):
        return MUSA_EXTENSION.gemm_mul_leaky_relu(
            x, self.gemm.weight, self.gemm.bias,
            self.multiplier, self.negative_slope)
