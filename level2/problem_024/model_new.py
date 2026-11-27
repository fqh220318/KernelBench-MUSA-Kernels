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

__global__ void kb_softmax_kernel(const float* x, float* o, long long pre, long long n, long long post) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = pre * post;
    if (idx >= total) return;
    long long p = idx / post;
    long long q = idx % post;
    const float* base = x + (p * n) * post + q;
    float m = -INFINITY;
    for (long long k = 0; k < n; ++k) m = fmaxf(m, base[k * post]);
    float s = 0.0f;
    for (long long k = 0; k < n; ++k) s += expf(base[k * post] - m);
    float* ob = o + (p * n) * post + q;
    for (long long k = 0; k < n; ++k) ob[k * post] = expf(base[k * post] - m) / s;
}

torch::Tensor kb_softmax(torch::Tensor x, int64_t dim) {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "kb_softmax: float32 required");
    auto xc = x.contiguous();
    long long nd = xc.dim();
    int64_t d = dim < 0 ? dim + nd : dim;
    TORCH_CHECK(d >= 0 && d < nd, "bad softmax dim");
    std::vector<int64_t> s = xc.sizes().vec();
    long long pre = 1, n = s[d], post = 1;
    for (int64_t i = 0; i < d; ++i) pre *= s[i];
    for (int64_t i = d + 1; i < nd; ++i) post *= s[i];
    auto o = torch::empty_like(xc);
    kb_softmax_kernel<<<kb_blocks(pre * post), 256>>>(xc.data_ptr<float>(), o.data_ptr<float>(), pre, n, post);
    kb_check_launch();
    return o;
}
"""

_KB = load_inline(
    name="kb_l2ops_p024",
    cpp_sources=_KB_SRC,
    functions=['kb_softmax'],
    verbose=False,
)

import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Simple model that performs a 3D convolution, applies minimum operation along a specific dimension, 
    and then applies softmax.
    """
    def __init__(self, in_channels, out_channels, kernel_size, dim):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.dim = dim

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W)
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, H, W)
        """
        _t1 = self.conv(x)
        x = _t1
        x = torch.min(x, dim=self.dim)[0]
        _t2 = _KB.kb_softmax(x, 1)
        x = _t2
        return x

batch_size = 128
in_channels = 3
out_channels = 24  # Increased output channels
D, H, W = 24, 32, 32  # Increased depth
kernel_size = 3
dim = 2  # Dimension along which to apply minimum operation (e.g., depth)

def get_inputs():
    return [torch.rand(batch_size, in_channels, D, H, W)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, dim]
