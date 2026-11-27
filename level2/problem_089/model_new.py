import torch
import torch.nn as nn
from kernelbench.musa_extension import load_inline

_KB_SRC = r"""
#include <torch/extension.h>
#include <musa_runtime.h>
#include <cmath>
#include <vector>
#include <algorithm>

// ---------------- unary / scale ----------------
__global__ void kb_unary_kernel(const float* x, float* o, long long n, int op, float p0, float p1) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    float r = v;
    switch (op) {
        case 0: r = fmaxf(v, 0.0f); break;                                   // relu
        case 1: r = 1.0f / (1.0f + expf(-v)); break;                         // sigmoid
        case 2: r = tanhf(v); break;                                         // tanh
        case 3: r = 0.5f * v * (1.0f + erff(v * 0.70710678f)); break;        // gelu
        case 4: r = v * tanhf(v > 20.0f ? v : log1pf(expf(v))); break;       // mish
        case 5: r = v * fminf(fmaxf(v + 3.0f, 0.0f), 6.0f) / 6.0f; break;    // hardswish
        case 6: r = v / (1.0f + expf(-v)); break;                            // silu
        case 7: r = fminf(fmaxf(v, p0), p1); break;                          // clamp
        case 8: r = v > 0.0f ? v : p0 * v; break;                            // leaky
        case 9: r = v > 20.0f ? v : log1pf(expf(v)); break;                  // softplus
        case 10: r = expf(v); break;                                         // exp
        case 11: r = logf(v); break;                                         // log
        case 12: r = sqrtf(v); break;                                        // sqrt
        case 13: r = fabsf(v); break;                                        // abs
        case 14: r = -v; break;                                              // neg
    }
    o[i] = r;
}

__global__ void kb_scale_kernel(const float* x, float* o, long long n, float m, float a) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = x[i] * m + a;
}

__global__ void kb_binary_kernel(const float* a, const float* b, float* o, long long n, int op) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i], y = b[i], r = x;
    switch (op) {
        case 0: r = x + y; break;
        case 1: r = x - y; break;
        case 2: r = x * y; break;
        case 3: r = x / y; break;
        case 4: r = fminf(x, y); break;
        case 5: r = fmaxf(x, y); break;
    }
    o[i] = r;
}

// ---------------- softmax along one dim ----------------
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

// ---------------- reduce (sum/mean/min/max) ----------------
__global__ void kb_reduce_kernel(const float* x, float* o, long long pre, long long n, long long post, int op) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pre * post) return;
    long long p = idx / post;
    long long q = idx % post;
    const float* base = x + (p * n) * post + q;
    float acc = base[0];
    for (long long k = 1; k < n; ++k) {
        float v = base[k * post];
        if (op == 0) acc += v;
        else if (op == 2) acc = fminf(acc, v);
        else if (op == 3) acc = fmaxf(acc, v);
        else acc += v;
    }
    if (op == 1 || op == 4) acc /= (float)n;
    o[idx] = acc;
}

// ---------------- logsumexp along one dim ----------------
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

// ---------------- batch norm (eval, channel-wise) ----------------
__global__ void kb_bn_kernel(const float* x, const float* rm, const float* rv, const float* w,
                             const float* b, float* o, long long n, long long spatial, long long channels,
                             float eps) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    long long c = (i / spatial) % channels;
    float inv = rsqrtf(rv[c] + eps);
    o[i] = (x[i] - rm[c]) * inv * w[c] + b[c];
}

// ---------------- group norm / instance norm ----------------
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

// ---------------- wrappers ----------------
static int kb_blocks(long long n) { return (int)((n + 255) / 256); }

torch::Tensor kb_unary(torch::Tensor x, int64_t op, double p0, double p1) {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "float32 only");
    auto xc = x.contiguous();
    auto o = torch::empty_like(xc);
    long long n = (long long)xc.numel();
    kb_unary_kernel<<<kb_blocks(n), 256>>>(xc.data_ptr<float>(), o.data_ptr<float>(), n, (int)op,
                                           (float)p0, (float)p1);
    return o;
}

torch::Tensor kb_scale(torch::Tensor x, double m, double a) {
    auto xc = x.contiguous();
    auto o = torch::empty_like(xc);
    long long n = (long long)xc.numel();
    kb_scale_kernel<<<kb_blocks(n), 256>>>(xc.data_ptr<float>(), o.data_ptr<float>(), n, (float)m, (float)a);
    return o;
}

torch::Tensor kb_binary(torch::Tensor x, torch::Tensor y, int64_t op) {
    auto bt = torch::broadcast_tensors({x, y});
    auto a = bt[0].contiguous();
    auto b = bt[1].contiguous();
    auto o = torch::empty_like(a);
    long long n = (long long)a.numel();
    kb_binary_kernel<<<kb_blocks(n), 256>>>(a.data_ptr<float>(), b.data_ptr<float>(), o.data_ptr<float>(),
                                            n, (int)op);
    return o;
}

torch::Tensor kb_softmax(torch::Tensor x, int64_t dim) {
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
    return o;
}

torch::Tensor kb_logsumexp(torch::Tensor x, int64_t dim, bool keepdim) {
    auto xc = x.contiguous();
    long long nd = xc.dim();
    int64_t d = dim < 0 ? dim + nd : dim;
    std::vector<int64_t> s = xc.sizes().vec();
    long long pre = 1, n = s[d], post = 1;
    for (int64_t i = 0; i < d; ++i) pre *= s[i];
    for (int64_t i = d + 1; i < nd; ++i) post *= s[i];
    auto o = torch::empty({pre, post}, xc.options());
    kb_lse_kernel<<<kb_blocks(pre * post), 256>>>(xc.data_ptr<float>(), o.data_ptr<float>(), pre, n, post);
    std::vector<int64_t> os;
    for (int64_t i = 0; i < nd; ++i) {
        if (i == d) { if (keepdim) os.push_back(1); }
        else os.push_back(s[i]);
    }
    return o.reshape(os);
}

torch::Tensor kb_reduce(torch::Tensor x, std::vector<int64_t> dims, bool keepdim, int64_t op) {
    auto xc = x.contiguous();
    long long nd = xc.dim();
    std::vector<int64_t> s = xc.sizes().vec();
    std::vector<int64_t> ds;
    for (auto d : dims) ds.push_back(d < 0 ? d + nd : d);
    std::sort(ds.begin(), ds.end());
    TORCH_CHECK(!ds.empty(), "reduce needs dims");
    long long pre = 1, n = 1, post = 1;
    for (int64_t i = 0; i < ds.front(); ++i) pre *= s[i];
    for (auto d : ds) n *= s[d];
    for (int64_t i = ds.back() + 1; i < nd; ++i) post *= s[i];
    auto o = torch::empty({pre, post}, xc.options());
    kb_reduce_kernel<<<kb_blocks(pre * post), 256>>>(xc.data_ptr<float>(), o.data_ptr<float>(), pre, n, post, (int)op);
    std::vector<int64_t> os;
    std::vector<char> red(nd, 0);
    for (auto d : ds) red[d] = 1;
    for (int64_t i = 0; i < nd; ++i) {
        if (red[i]) { if (keepdim) os.push_back(1); }
        else os.push_back(s[i]);
    }
    return o.reshape(os);
}

torch::Tensor kb_batch_norm(torch::Tensor x, torch::Tensor rm, torch::Tensor rv, torch::Tensor w,
                            torch::Tensor b, double eps) {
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
    return o;
}

torch::Tensor kb_group_norm(torch::Tensor x, torch::Tensor w, torch::Tensor b, int64_t groups, double eps) {
    auto xc = x.contiguous();
    long long N = xc.size(0), C = xc.size(1);
    long long spatial = 1;
    for (int64_t i = 2; i < xc.dim(); ++i) spatial *= xc.size(i);
    auto mean = torch::zeros({N * groups}, xc.options());
    auto rstd = torch::zeros({N * groups}, xc.options());
    long long ng = N * groups;
    kb_gn_stats_kernel<<<kb_blocks(ng), 256>>>(xc.data_ptr<float>(), mean.data_ptr<float>(),
                                               rstd.data_ptr<float>(), N, C, spatial, groups, (float)eps);
    auto o = torch::empty_like(xc);
    long long n = (long long)xc.numel();
    auto wc = w.contiguous(); auto bc = b.contiguous();
    kb_gn_apply_kernel<<<kb_blocks(n), 256>>>(xc.data_ptr<float>(), wc.data_ptr<float>(), bc.data_ptr<float>(),
                                              mean.data_ptr<float>(), rstd.data_ptr<float>(),
                                              o.data_ptr<float>(), n, spatial, C, groups);
    return o;
}

torch::Tensor kb_instance_norm(torch::Tensor x, c10::optional<torch::Tensor> w_opt,
                               c10::optional<torch::Tensor> b_opt, double eps) {
    auto xc = x.contiguous();
    long long N = xc.size(0), C = xc.size(1);
    long long spatial = 1;
    for (int64_t i = 2; i < xc.dim(); ++i) spatial *= xc.size(i);
    auto mean = torch::zeros({N * C}, xc.options());
    auto rstd = torch::zeros({N * C}, xc.options());
    long long nc = N * C;
    kb_in_stats_kernel<<<kb_blocks(nc), 256>>>(xc.data_ptr<float>(), mean.data_ptr<float>(),
                                               rstd.data_ptr<float>(), N, C, spatial, (float)eps);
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
    return o;
}
"""

_KB = load_inline(
    name="kb_l2ops_p089",
    cpp_sources=_KB_SRC,
    functions=['kb_unary', 'kb_scale', 'kb_binary', 'kb_softmax', 'kb_logsumexp', 'kb_reduce', 'kb_batch_norm', 'kb_group_norm', 'kb_instance_norm'],
    verbose=False,
)

import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    A model that performs a sequence of operations:
        - ConvTranspose3d
        - MaxPool3d
        - Softmax
        - Subtract
        - Swish
        - Max
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, pool_stride, pool_padding):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.max_pool = nn.MaxPool3d(kernel_size=pool_kernel_size, stride=pool_stride, padding=pool_padding)
        self.subtract = nn.Parameter(torch.randn(out_channels)) # Assuming subtraction is element-wise across channels

    def forward(self, x):
        _t1 = self.conv_transpose(x)
        x = _t1
        _t2 = self.max_pool(x)
        x = _t2
        _t3 = _KB.kb_softmax(x, 1)
        x = _t3
        _t4 = _KB.kb_binary(x, self.subtract.view(1, -1, 1, 1, 1), 1)
        x = _t4
        _t5 = _KB.kb_unary(x, 1, 0.0, 0.0)
        _t6 = _KB.kb_binary(_t5, x, 2)
        x = _t6
        _t7 = _KB.kb_reduce(x, (1,), False, 3)
        x = _t7
        return x

batch_size = 128
in_channels = 3
out_channels = 16
depth, height, width = 16, 32, 32
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
pool_kernel_size = 2
pool_stride = 2
pool_padding = 0

def get_inputs():
    return [torch.rand(batch_size, in_channels, depth, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, pool_stride, pool_padding]
