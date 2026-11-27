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
"""

_KB = load_inline(
    name="kb_l2ops_p018",
    cpp_sources=_KB_SRC,
    functions=['kb_logsumexp', 'kb_reduce'],
    verbose=False,
)

import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Model that performs a sequence of operations:
        - Matrix multiplication
        - Summation
        - Max
        - Average pooling
        - LogSumExp
        - LogSumExp
    """
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, 1).
        """
        _t1 = self.linear(x)
        x = _t1
        _t2 = _KB.kb_reduce(x, (1,), True, 0)
        x = _t2
        _t3 = _KB.kb_reduce(x, (1,), True, 3)
        x = _t3
        _t4 = _KB.kb_reduce(x, (1,), True, 1)
        x = _t4
        _t5 = _KB.kb_logsumexp(x, 1, True)
        x = _t5
        _t6 = _KB.kb_logsumexp(x, 1, True)
        x = _t6
        return x

batch_size = 1024
in_features  = 8192  
out_features = 8192

def get_inputs():
    return [torch.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features]
