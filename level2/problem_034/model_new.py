import torch
import torch.nn as nn
from kernelbench.musa_extension import load_inline

_KB_SRC = r"""
#include <torch/extension.h>
#include <musa_runtime.h>
#include <cmath>
#include <vector>
#include <algorithm>

static int kb_blocks(long long n) { return (int)((n + 255) / 256); }

static void kb_check_launch() {
    musaError_t err = musaGetLastError();
    TORCH_CHECK(err == musaSuccess, "MUSA kernel launch failed: ", musaGetErrorString(err));
}

__global__ void kb_scale_kernel(const float* x, float* o, long long n, float m, float a) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = x[i] * m + a;
}

torch::Tensor kb_scale(torch::Tensor x, double m, double a) {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "kb_scale: float32 required");
    auto xc = x.contiguous();
    auto o = torch::empty_like(xc);
    long long n = (long long)xc.numel();
    kb_scale_kernel<<<kb_blocks(n), 256>>>(xc.data_ptr<float>(), o.data_ptr<float>(), n, (float)m, (float)a);
    kb_check_launch();
    return o;
}

__global__ void kb_unary_kernel(const float* x, float* o, long long n, int op, float p0, float p1) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    float r = v;
    switch (op) {
        case 0: r = fmaxf(v, 0.0f); break;
        case 1: r = 1.0f / (1.0f + expf(-v)); break;
        case 2: r = tanhf(v); break;
        case 3: r = 0.5f * v * (1.0f + erff(v * 0.70710678f)); break;
        case 4: r = v * tanhf(v > 20.0f ? v : log1pf(expf(v))); break;
        case 5: r = v * fminf(fmaxf(v + 3.0f, 0.0f), 6.0f) / 6.0f; break;
        case 6: r = v / (1.0f + expf(-v)); break;
        case 7: r = fminf(fmaxf(v, p0), p1); break;
        case 8: r = v > 0.0f ? v : p0 * v; break;
        case 9: r = v > 20.0f ? v : log1pf(expf(v)); break;
        case 10: r = expf(v); break;
        case 11: r = logf(v); break;
        case 12: r = sqrtf(v); break;
        case 13: r = fabsf(v); break;
        case 14: r = -v; break;
    }
    o[i] = r;
}

torch::Tensor kb_unary(torch::Tensor x, int64_t op, double p0, double p1) {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "float32 only");
    auto xc = x.contiguous();
    auto o = torch::empty_like(xc);
    long long n = (long long)xc.numel();
    kb_unary_kernel<<<kb_blocks(n), 256>>>(xc.data_ptr<float>(), o.data_ptr<float>(), n, (int)op,
                                           (float)p0, (float)p1);
    kb_check_launch();
    return o;
}
"""

_KB = load_inline(
    name="kb_l2ops_p034",
    cpp_sources=_KB_SRC,
    functions=['kb_scale', 'kb_unary'],
    verbose=False,
)

import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Model that performs a 3D transposed convolution, layer normalization, GELU activation, and scaling.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True, eps=1e-5, scaling_factor=1.0):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.layer_norm = nn.LayerNorm(out_channels, eps=eps)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, D', H', W').
        """
        _t1 = self.conv_transpose(x)
        x = _t1
        _t2 = self.layer_norm(x)
        x = _t2
        _t3 = _KB.kb_unary(x, 3, 0.0, 0.0)
        x = _t3
        _t4 = _KB.kb_scale(x, self.scaling_factor, 0.0)
        x = _t4
        return x

batch_size = 32
in_channels = 32
out_channels = 64
D, H, W = 16, 32, 32
kernel_size = 4
stride = 2
padding = 1
bias = True
eps = 1e-5
scaling_factor = 1.0

def get_inputs():
    return [torch.rand(batch_size, in_channels, D, H, W)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, bias, eps, scaling_factor]
