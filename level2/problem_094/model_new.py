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

struct KBShape {
    long long ndim;
    long long shape[8];
    long long as[8];
    long long bs[8];
};

__global__ void kb_binary_kernel(const float* a, const float* b, float* o, long long n,
                                 KBShape s, int op) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    long long rem = idx, ao = 0, bo = 0;
    for (long long d = s.ndim - 1; d >= 0; --d) {
        long long i = rem % s.shape[d];
        rem /= s.shape[d];
        ao += i * s.as[d];
        bo += i * s.bs[d];
    }
    float x = a[ao], y = b[bo], r = x;
    switch (op) {
        case 0: r = x + y; break;
        case 1: r = x - y; break;
        case 2: r = x * y; break;
        case 3: r = x / y; break;
        case 4: r = fminf(x, y); break;
        case 5: r = fmaxf(x, y); break;
    }
    o[idx] = r;
}

static void kb_fill_strides(const torch::Tensor& t, const std::vector<int64_t>& osz,
                            long long* out, long long ndim) {
    long long td = (long long)t.dim();
    for (long long d = 0; d < ndim; ++d) {
        long long src = td - (ndim - d);
        if (src < 0 || t.size(src) == 1) {
            out[d] = 0;
        } else {
            out[d] = t.stride(src);
        }
    }
}

torch::Tensor kb_binary(torch::Tensor x, torch::Tensor y, int64_t op) {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 && y.scalar_type() == torch::kFloat32,
                "kb_binary: float32 required");
    TORCH_CHECK(op >= 0 && op <= 5, "kb_binary: invalid op");
    if (y.device() != x.device()) y = y.to(x.device());
    auto bt = torch::broadcast_tensors({x, y});
    auto osz = bt[0].sizes().vec();
    TORCH_CHECK(osz.size() <= 8, "kb_binary: too many dims");
    KBShape s;
    s.ndim = (long long)osz.size();
    for (long long d = 0; d < s.ndim; ++d) s.shape[d] = osz[d];
    // stride-based broadcast: never materialize the expanded inputs
    kb_fill_strides(x, osz, s.as, s.ndim);
    kb_fill_strides(y, osz, s.bs, s.ndim);
    for (long long d = 0; d < s.ndim; ++d) {
        TORCH_CHECK(s.as[d] >= 0 && s.bs[d] >= 0, "kb_binary: negative strides are not supported");
    }
    auto o = torch::empty(osz, x.options());
    long long n = (long long)o.numel();
    kb_binary_kernel<<<kb_blocks(n), 256>>>(x.data_ptr<float>(), y.data_ptr<float>(), o.data_ptr<float>(),
                                            n, s, (int)op);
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
    name="kb_l2ops_p094",
    cpp_sources=_KB_SRC,
    functions=['kb_binary', 'kb_group_norm', 'kb_unary'],
    verbose=False,
)

import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    A model that performs a GEMM, BiasAdd, Hardtanh, Mish, and GroupNorm operations in sequence.
    """
    def __init__(self, in_features, out_features, bias_shape, num_groups):
        super(ModelNew, self).__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.hardtanh = nn.Hardtanh()
        self.mish = nn.Mish()
        self.groupnorm = nn.GroupNorm(num_groups=num_groups, num_channels=out_features)

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_features).
        """
        _t1 = self.gemm(x)
        x = _t1
        _t2 = _KB.kb_binary(x, self.bias, 0)
        x = _t2
        _t3 = _KB.kb_unary(x, 7, self.hardtanh.min_val, self.hardtanh.max_val)
        x = _t3
        _t4 = _KB.kb_unary(x, 4, 0.0, 0.0)
        x = _t4
        _t5 = _KB.kb_group_norm(x, self.groupnorm.weight, self.groupnorm.bias, self.groupnorm.num_groups, self.groupnorm.eps)
        x = _t5
        return x


batch_size = 1024
in_features = 8192
out_features = 8192
bias_shape = (out_features,)
num_groups = 256

def get_inputs():
    return [torch.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, bias_shape, num_groups]
