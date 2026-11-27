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

__global__ void kb_bn_kernel(const float* x, const float* rm, const float* rv, const float* w,
                             const float* b, float* o, long long n, long long spatial, long long channels,
                             float eps) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    long long c = (i / spatial) % channels;
    float inv = rsqrtf(rv[c] + eps);
    o[i] = (x[i] - rm[c]) * inv * w[c] + b[c];
}

torch::Tensor kb_batch_norm(torch::Tensor x, torch::Tensor rm, torch::Tensor rv, torch::Tensor w,
                            torch::Tensor b, double eps) {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "kb_batch_norm: float32 required");
    auto xc = x.contiguous();
    long long nd = xc.dim();
    long long channels = xc.size(1);
    long long spatial = 1;
    for (int64_t i = 2; i < nd; ++i) spatial *= xc.size(i);
    auto o = torch::empty_like(xc);
    long long n = (long long)xc.numel();
    auto rmc = rm.contiguous(); auto rvc = rv.contiguous();
    auto wc = w.contiguous(); auto bc = b.contiguous();
    kb_bn_kernel<<<kb_blocks(n), 256>>>(xc.data_ptr<float>(), rmc.data_ptr<float>(), rvc.data_ptr<float>(),
                                        wc.data_ptr<float>(), bc.data_ptr<float>(), o.data_ptr<float>(),
                                        n, spatial, channels, (float)eps);
    kb_check_launch();
    return o;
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
"""

_KB = load_inline(
    name="kb_l2ops_p077",
    cpp_sources=_KB_SRC,
    functions=['kb_batch_norm', 'kb_scale'],
    verbose=False,
)

import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Model that performs a 3D transposed convolution, scales the output, applies batch normalization, 
    and then performs global average pooling. 
    """
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size)
        self.scale_factor = scale_factor
        self.batch_norm = nn.BatchNorm3d(out_channels, eps=eps, momentum=momentum)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))

    def forward(self, x):
        _t1 = self.conv_transpose(x)
        x = _t1
        _t2 = _KB.kb_scale(x, self.scale_factor, 0.0)
        x = _t2
        _t3 = _KB.kb_batch_norm(x, self.batch_norm.running_mean, self.batch_norm.running_var, self.batch_norm.weight, self.batch_norm.bias, self.batch_norm.eps)
        x = _t3
        _t4 = self.global_avg_pool(x)
        x = _t4
        return x

batch_size = 16
in_channels = 64
out_channels = 128
depth, height, width = 16, 32, 32
kernel_size = 5
scale_factor = 2.0

def get_inputs():
    return [torch.rand(batch_size, in_channels, depth, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, scale_factor]
