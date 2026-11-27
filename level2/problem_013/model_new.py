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

torch::Tensor kb_reduce(torch::Tensor x, std::vector<int64_t> dims, bool keepdim, int64_t op) {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "kb_reduce: float32 required");
    auto xc = x.contiguous();
    long long nd = xc.dim();
    std::vector<int64_t> s = xc.sizes().vec();
    std::vector<int64_t> ds;
    for (auto d : dims) ds.push_back(d < 0 ? d + nd : d);
    std::sort(ds.begin(), ds.end());
    TORCH_CHECK(!ds.empty(), "reduce needs dims");
    TORCH_CHECK((long long)ds.size() <= 8, "kb_reduce: too many dims");
    for (size_t i = 1; i < ds.size(); ++i) {
        TORCH_CHECK(ds[i] == ds[i - 1] + 1, "kb_reduce: dims must form a contiguous block");
    }
    TORCH_CHECK(ds.front() >= 0 && ds.back() < nd, "kb_reduce: dim out of range");
    TORCH_CHECK(op >= 0 && op <= 4, "kb_reduce: invalid op");
    long long pre = 1, n = 1, post = 1;
    for (int64_t i = 0; i < ds.front(); ++i) pre *= s[i];
    for (auto d : ds) n *= s[d];
    for (int64_t i = ds.back() + 1; i < nd; ++i) post *= s[i];
    TORCH_CHECK(n > 0, "kb_reduce: cannot reduce an empty dimension");
    auto o = torch::empty({pre, post}, xc.options());
    kb_reduce_kernel<<<kb_blocks(pre * post), 256>>>(xc.data_ptr<float>(), o.data_ptr<float>(), pre, n, post, (int)op);
    kb_check_launch();
    std::vector<int64_t> os;
    std::vector<char> red(nd, 0);
    for (auto d : ds) red[d] = 1;
    for (int64_t i = 0; i < nd; ++i) {
        if (red[i]) { if (keepdim) os.push_back(1); }
        else os.push_back(s[i]);
    }
    return o.reshape(os);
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
    name="kb_l2ops_p013",
    cpp_sources=_KB_SRC,
    functions=['kb_binary', 'kb_reduce', 'kb_scale', 'kb_softmax', 'kb_unary'],
    verbose=False,
)

import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Model that performs a series of operations:
    1. Transposed 3D convolution
    2. Mean pooling (across depth)
    3. Addition
    4. Softmax (across channels)
    5. Tanh activation
    6. Scaling
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scaling_factor):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(1, out_channels, 1, 1, 1))  # Broadcastable bias over channels
        self.scaling_factor = scaling_factor

    def forward(self, x):
        _t1 = self.conv_transpose(x)
        x = _t1
        _t2 = _KB.kb_reduce(x, (2,), True, 1)
        x = _t2
        _t3 = _KB.kb_binary(x, self.bias, 0)
        x = _t3
        _t4 = _KB.kb_softmax(x, 1)
        x = _t4
        _t5 = _KB.kb_unary(x, 2, 0.0, 0.0)
        x = _t5
        _t6 = _KB.kb_scale(x, self.scaling_factor, 0.0)
        x = _t6
        return x

# === Test config ===
batch_size = 16
in_channels  = 16  
out_channels = 64  
depth = 32; height = width = 128  
kernel_size  = 3
stride       = 1  
padding = 1
scaling_factor = 2.0

def get_inputs():
    return [torch.rand(batch_size, in_channels, depth, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, scaling_factor]
