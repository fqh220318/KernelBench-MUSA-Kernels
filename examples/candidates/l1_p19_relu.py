"""Demonstration MUSA candidate for the official L1/P19 ReLU task.

The evaluator injects MUSA_EXTENSION after compiling the two source literals.
"""
import torch.nn as nn

MUSA_CPP_SRC = r"""
#include <torch/extension.h>

torch::Tensor relu(torch::Tensor input);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("relu", &relu, "ReLU over a contiguous MUSA float32 tensor");
}
"""

MUSA_DEVICE_SRC = r"""
#include <torch/extension.h>
#include <musa_runtime.h>
#include <torch_musa/csrc/core/MUSAStream.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

__global__ void relu_kernel(const float* input, float* output, uint64_t count) {
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t step = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (; index < count; index += step) {
        const float value = input[index];
        output[index] = value > 0.0f ? value : (isnan(value) ? value : 0.0f);
    }
}

torch::Tensor relu(torch::Tensor input) {
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "input must be float32");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");

    auto output = torch::empty_like(input);
    const uint64_t count = static_cast<uint64_t>(input.numel());
    if (count == 0) {
        return output;
    }

    constexpr int threads = 256;
    const uint64_t required = (count + threads - 1) / threads;
    const int blocks = static_cast<int>(std::min<uint64_t>(required, 65535));
    auto stream = c10::musa::getCurrentMUSAStream().stream();
    relu_kernel<<<blocks, threads, 0, stream>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), count);
    return output;
}
"""

MUSA_FUNCTIONS = ["relu"]


class ModelNew(nn.Module):
    def forward(self, x):
        return MUSA_EXTENSION.relu(x)
