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

__global__ void kb_in_stats_kernel(const float* x, float* mean, float* rstd, long long N, long long C,
                                   long long spatial, float eps) {
    long long nc = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (nc >= N * C) return;
    const float* base = x + nc * spatial;
    double sum = 0.0, sq = 0.0;
    for (long long i = 0; i < spatial; ++i) {
        double v = (double)base[i];
        sum += v; sq += v * v;
    }
    double m = sum / (double)spatial;
    double v = sq / (double)spatial - m * m;
    mean[nc] = (float)m;
    rstd[nc] = (float)(1.0 / sqrt(v + eps));
}

__global__ void kb_in_apply_kernel(const float* x, const float* w, const float* b, const float* mean,
                                   const float* rstd, float* o, long long n, long long spatial,
                                   long long channels) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    long long c = (i / spatial) % channels;
    long long nc = i / spatial;
    float wv = w ? w[c] : 1.0f;
    float bv = b ? b[c] : 0.0f;
    o[i] = (x[i] - mean[nc]) * rstd[nc] * wv + bv;
}

torch::Tensor kb_instance_norm(torch::Tensor x, c10::optional<torch::Tensor> w_opt,
                               c10::optional<torch::Tensor> b_opt, double eps) {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "kb_instance_norm: float32 required");
    auto xc = x.contiguous();
    long long N = xc.size(0), C = xc.size(1);
    long long spatial = 1;
    for (int64_t i = 2; i < xc.dim(); ++i) spatial *= xc.size(i);
    auto mean = torch::zeros({N * C}, xc.options());
    auto rstd = torch::zeros({N * C}, xc.options());
    long long nc = N * C;
    kb_in_stats_kernel<<<kb_blocks(nc), 256>>>(xc.data_ptr<float>(), mean.data_ptr<float>(),
                                               rstd.data_ptr<float>(), N, C, spatial, (float)eps);
    kb_check_launch();
    auto o = torch::empty_like(xc);
    long long n = (long long)xc.numel();
    torch::Tensor wc, bc;
    if (w_opt.has_value() && w_opt->defined()) wc = w_opt->contiguous();
    if (b_opt.has_value() && b_opt->defined()) bc = b_opt->contiguous();
    const float* wp = wc.defined() ? wc.data_ptr<float>() : nullptr;
    const float* bp = bc.defined() ? bc.data_ptr<float>() : nullptr;
    kb_in_apply_kernel<<<kb_blocks(n), 256>>>(xc.data_ptr<float>(), wp, bp,
                                              mean.data_ptr<float>(), rstd.data_ptr<float>(),
                                              o.data_ptr<float>(), n, spatial, C);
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
    name="kb_l2ops_p017",
    cpp_sources=_KB_SRC,
    functions=['kb_instance_norm', 'kb_scale'],
    verbose=False,
)

import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Simple model that performs a convolution, applies Instance Normalization, and divides by a constant.
    """
    def __init__(self, in_channels, out_channels, kernel_size, divide_by):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.instance_norm = nn.InstanceNorm2d(out_channels)
        self.divide_by = divide_by

    def forward(self, x):
        _t1 = self.conv(x)
        x = _t1
        _t2 = _KB.kb_instance_norm(x, self.instance_norm.weight, self.instance_norm.bias, self.instance_norm.eps)
        x = _t2
        _t3 = _KB.kb_scale(x, 1.0 / float(self.divide_by), 0.0)
        x = _t3
        return x

batch_size = 128
in_channels  = 64  
out_channels = 128  
height = width = 128  
kernel_size = 3
divide_by = 2.0

def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, divide_by]
