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
    name="kb_l2ops_p040",
    cpp_sources=_KB_SRC,
    functions=['kb_binary', 'kb_scale'],
    verbose=False,
)

import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    A model that performs a matrix multiplication, scaling, and residual addition.

    Args:
        in_features (int): Number of input features.
        out_features (int): Number of output features.
        scaling_factor (float): Scaling factor to apply after matrix multiplication.
    """
    def __init__(self, in_features, out_features, scaling_factor):
        super(ModelNew, self).__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        """
        Forward pass of the model.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_features).
        """
        _t1 = self.matmul(x)
        x = _t1
        original_x = x.clone().detach()
        _t2 = _KB.kb_scale(x, self.scaling_factor, 0.0)
        x = _t2
        _t3 = _KB.kb_binary(x, original_x, 0)
        x = _t3
        return x

batch_size = 16384
in_features = 4096
out_features = 4096
scaling_factor = 0.5

def get_inputs():
    return [torch.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, scaling_factor]
