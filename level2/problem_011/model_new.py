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

__global__ void kb_gn_stats_kernel(const float* x, float* mean, float* rstd, long long N, long long C,
                                   long long spatial, long long groups, float eps) {
    long long ng = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (ng >= N * groups) return;
    long long n = ng / groups;
    long long g = ng % groups;
    long long cg = C / groups;
    double sum = 0.0, sq = 0.0;
    long long cnt = cg * spatial;
    for (long long c = 0; c < cg; ++c) {
        const float* base = x + ((n * C) + g * cg + c) * spatial;
        for (long long i = 0; i < spatial; ++i) {
            double v = (double)base[i];
            sum += v; sq += v * v;
        }
    }
    double m = sum / (double)cnt;
    double v = sq / (double)cnt - m * m;
    mean[ng] = (float)m;
    rstd[ng] = (float)(1.0 / sqrt(v + eps));
}

__global__ void kb_gn_apply_kernel(const float* x, const float* w, const float* b, const float* mean,
                                   const float* rstd, float* o, long long n, long long spatial,
                                   long long channels, long long groups) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    long long c = (i / spatial) % channels;
    long long nc = i / (spatial * channels);
    long long g = c / (channels / groups);
    o[i] = (x[i] - mean[nc * groups + g]) * rstd[nc * groups + g] * w[c] + b[c];
}

torch::Tensor kb_group_norm(torch::Tensor x, torch::Tensor w, torch::Tensor b, int64_t groups, double eps) {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "kb_group_norm: float32 required");
    auto xc = x.contiguous();
    long long N = xc.size(0), C = xc.size(1);
    long long spatial = 1;
    for (int64_t i = 2; i < xc.dim(); ++i) spatial *= xc.size(i);
    auto mean = torch::zeros({N * groups}, xc.options());
    auto rstd = torch::zeros({N * groups}, xc.options());
    long long ng = N * groups;
    kb_gn_stats_kernel<<<kb_blocks(ng), 256>>>(xc.data_ptr<float>(), mean.data_ptr<float>(),
                                               rstd.data_ptr<float>(), N, C, spatial, groups, (float)eps);
    kb_check_launch();
    auto o = torch::empty_like(xc);
    long long n = (long long)xc.numel();
    auto wc = w.contiguous(); auto bc = b.contiguous();
    kb_gn_apply_kernel<<<kb_blocks(n), 256>>>(xc.data_ptr<float>(), wc.data_ptr<float>(), bc.data_ptr<float>(),
                                              mean.data_ptr<float>(), rstd.data_ptr<float>(),
                                              o.data_ptr<float>(), n, spatial, C, groups);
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
    name="kb_l2ops_p011",
    cpp_sources=_KB_SRC,
    functions=['kb_batch_norm', 'kb_group_norm', 'kb_unary'],
    verbose=False,
)

import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Model that performs a transposed convolution, batch normalization, tanh activation, max pooling, and group normalization.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, num_groups):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.batch_norm = nn.BatchNorm2d(out_channels)
        self.tanh = nn.Tanh()
        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)

    def forward(self, x):
        _t1 = self.conv_transpose(x)
        x = _t1
        _t2 = _KB.kb_batch_norm(x, self.batch_norm.running_mean, self.batch_norm.running_var, self.batch_norm.weight, self.batch_norm.bias, self.batch_norm.eps)
        x = _t2
        _t3 = _KB.kb_unary(x, 2, 0.0, 0.0)
        x = _t3
        _t4 = self.max_pool(x)
        x = _t4
        _t5 = _KB.kb_group_norm(x, self.group_norm.weight, self.group_norm.bias, self.group_norm.num_groups, self.group_norm.eps)
        x = _t5
        return x

batch_size = 512
in_channels  = 64  
out_channels = 128  
height = width = 2048  
kernel_size  = 5
stride       = 1  
padding      = 1
groups       = 8
num_groups   = 8
height, width = 32, 32

def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, groups, num_groups]
