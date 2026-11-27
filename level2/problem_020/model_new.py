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
"""

_KB = load_inline(
    name="kb_l2ops_p020",
    cpp_sources=_KB_SRC,
    functions=['kb_binary'],
    verbose=False,
)

import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Model that performs a 3D transposed convolution, followed by a sum, 
    a residual add, a multiplication, and another residual add.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        _t1 = self.conv_transpose(x)
        x = _t1
        original_x = x.clone().detach()
        _t2 = _KB.kb_binary(x, self.bias, 0)
        x = _t2
        _t3 = _KB.kb_binary(x, original_x, 0)
        x = _t3
        _t4 = _KB.kb_binary(x, original_x, 2)
        x = _t4
        _t5 = _KB.kb_binary(x, original_x, 0)
        x = _t5
        return x

batch_size = 16
in_channels = 32
out_channels = 64
depth, height, width = 16, 32, 32
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
bias_shape = (out_channels, 1, 1, 1)

def get_inputs():
    return [torch.rand(batch_size, in_channels, depth, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]
