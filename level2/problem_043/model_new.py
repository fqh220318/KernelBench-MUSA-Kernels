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

__global__ void kb_lse_kernel(const float* x, float* o, long long pre, long long n, long long post) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pre * post) return;
    long long p = idx / post;
    long long q = idx % post;
    const float* base = x + (p * n) * post + q;
    float m = -INFINITY;
    for (long long k = 0; k < n; ++k) m = fmaxf(m, base[k * post]);
    float s = 0.0f;
    for (long long k = 0; k < n; ++k) s += expf(base[k * post] - m);
    o[idx] = m + logf(s);
}

torch::Tensor kb_logsumexp(torch::Tensor x, int64_t dim, bool keepdim) {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "kb_logsumexp: float32 required");
    auto xc = x.contiguous();
    long long nd = xc.dim();
    int64_t d = dim < 0 ? dim + nd : dim;
    std::vector<int64_t> s = xc.sizes().vec();
    long long pre = 1, n = s[d], post = 1;
    for (int64_t i = 0; i < d; ++i) pre *= s[i];
    for (int64_t i = d + 1; i < nd; ++i) post *= s[i];
    auto o = torch::empty({pre, post}, xc.options());
    kb_lse_kernel<<<kb_blocks(pre * post), 256>>>(xc.data_ptr<float>(), o.data_ptr<float>(), pre, n, post);
    kb_check_launch();
    std::vector<int64_t> os;
    for (int64_t i = 0; i < nd; ++i) {
        if (i == d) { if (keepdim) os.push_back(1); }
        else os.push_back(s[i]);
    }
    return o.reshape(os);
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
    name="kb_l2ops_p043",
    cpp_sources=_KB_SRC,
    functions=['kb_logsumexp', 'kb_unary'],
    verbose=False,
)

import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Model that performs a 3D convolution, max pooling, log sum exp, and ReLU activation.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.max_pool = nn.MaxPool3d(kernel_size=2, stride=2)

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (batch_size, in_channels, depth, height, width)
        Returns:
            Output tensor of shape (batch_size, out_channels, depth', height', width')
        """
        _t1 = self.conv(x)
        x = _t1
        _t2 = self.max_pool(x)
        x = _t2
        _t3 = _KB.kb_logsumexp(x, 1, True)
        x = _t3
        _t4 = _KB.kb_unary(x, 0, 0.0, 0.0)
        x = _t4
        return x

batch_size = 4
in_channels = 32
out_channels = 64
depth, height, width = 32, 128, 128
kernel_size = 3
stride = 1
padding = 1

def get_inputs():
    return [torch.rand(batch_size, in_channels, depth, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding]
