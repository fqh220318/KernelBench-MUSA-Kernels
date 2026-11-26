# --------------------------------------------------------
# Swin Transformer V2
# Copyright (c) 2022 Microsoft
# Licensed under The MIT License [see LICENSE for details]
# Written by Ze Liu
# --------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import collections
from itertools import repeat
from kernelbench.musa_extension import load_inline

def _ntuple(n):
    def parse(x):
        if isinstance(x, collections.abc.Iterable) and not isinstance(x, str):
            return tuple(x)
        return tuple(repeat(x, n))
    return parse
to_2tuple = _ntuple(2)


FMHA_BIAS_SOURCE = r"""#include <torch/extension.h>
#include <musa_runtime.h>
#include <cstdint>
#include <cfloat>
#include <cmath>

// Swin window attention core.  One CTA owns one (window, head) and computes
// the whole N x N window attention.  Packed Q/K/V rows are unpacked and Q/K
// are normalized in shared memory; raw scores (dot * learned logit scale +
// continuous relative-position bias (+ mask)) fill a shared N x N tile, each
// row is softmaxed, then O = P V.  The output is written in B,N,C order so the
// caller does not need a transpose/copy before the output projection.
#define WBLK 256

// Evaluate the continuous-position MLP on device without delegating an
// in-scope attention operation to a framework linear/ReLU implementation.
// One CTA owns one relative coordinate; the first layer is shared by all
// heads, then one thread produces each head's table value.
__global__ void cpb_kernel(
    const float* __restrict__ coords, const float* __restrict__ w1,
    const float* __restrict__ b1, const float* __restrict__ w2,
    float* __restrict__ output, int hidden, int heads) {
    const int point = blockIdx.x;
    const int tid = threadIdx.x;
    const float y = coords[point * 2];
    const float x = coords[point * 2 + 1];

    extern __shared__ float activation[];
    for (int i = tid; i < hidden; i += WBLK) {
        const float value = y * w1[i * 2] + x * w1[i * 2 + 1] + b1[i];
        activation[i] = fmaxf(value, 0.0f);
    }
    __syncthreads();

    for (int h = tid; h < heads; h += WBLK) {
        float value = 0.0f;
        const float* row = w2 + h * hidden;
        for (int i = 0; i < hidden; ++i) value += activation[i] * row[i];
        output[point * heads + h] = value;
    }
}

torch::Tensor cpb(torch::Tensor coords, torch::Tensor w1,
                  torch::Tensor b1, torch::Tensor w2) {
    TORCH_CHECK(coords.is_contiguous() && w1.is_contiguous() &&
                b1.is_contiguous() && w2.is_contiguous(), "CPB inputs must be contiguous");
    TORCH_CHECK(coords.scalar_type() == torch::kFloat32, "CPB inputs must be float32");
    const int points = coords.numel() / 2;
    const int hidden = w1.size(0);
    const int heads = w2.size(0);
    torch::Tensor output = torch::empty({points, heads}, coords.options());
    cpb_kernel<<<points, WBLK, static_cast<size_t>(hidden) * sizeof(float)>>>(
        coords.data_ptr<float>(), w1.data_ptr<float>(), b1.data_ptr<float>(),
        w2.data_ptr<float>(), output.data_ptr<float>(), hidden, heads);
    return output;
}

__global__ void fmha_bias_kernel(
    const float* __restrict__ QKV, const float* __restrict__ q_bias,
    const float* __restrict__ v_bias, float* __restrict__ O,
    const float* __restrict__ logits, const float* __restrict__ rel_table,
    const int64_t* __restrict__ rel_index,
    const float* __restrict__ mask, int use_mask, int mask_nw,
    int use_qkv_bias, int num_heads, int win, int head_dim) {
    const int bh = blockIdx.x;
    const int wid = bh / num_heads;
    const int h = bh % num_heads;
    const int tid = threadIdx.x;
    const int N = win;
    const int d = head_dim;
    const int w = use_mask ? (wid % mask_nw) : 0;

    extern __shared__ float smem[];
    float* q_s = smem;               // N * d
    float* k_s = q_s + N * d;        // N * d
    float* v_s = k_s + N * d;        // N * d
    float* s_s = v_s + N * d;        // N * N scores / probs

    // F.linear emits [window, token, 3 * heads * d].  Reading that packed
    // tensor here removes three framework-side permute/contiguous copies.
    for (int idx = tid; idx < N * d; idx += WBLK) {
        const int r = idx / d;
        const int c = idx % d;
        const int64_t token = static_cast<int64_t>(wid) * N + r;
        const int64_t base = token * (3 * num_heads * d) + h * d + c;
        const float qb = use_qkv_bias ? q_bias[h * d + c] : 0.0f;
        const float vb = use_qkv_bias ? v_bias[h * d + c] : 0.0f;
        q_s[idx] = QKV[base] + qb;
        k_s[idx] = QKV[base + num_heads * d];
        v_s[idx] = QKV[base + 2 * num_heads * d] + vb;
    }
    __syncthreads();

    // Cosine normalization is part of the declared attention kernel.  One
    // thread owns a row because d is small (32 in the frozen model), then the
    // normalized rows are consumed by all score threads.
    for (int r = tid; r < N; r += WBLK) {
        float q_norm2 = 0.0f;
        float k_norm2 = 0.0f;
        for (int c = 0; c < d; ++c) {
            const float qv = q_s[r * d + c];
            const float kv = k_s[r * d + c];
            q_norm2 += qv * qv;
            k_norm2 += kv * kv;
        }
        const float q_inv = 1.0f / fmaxf(sqrtf(q_norm2), 1.0e-12f);
        const float k_inv = 1.0f / fmaxf(sqrtf(k_norm2), 1.0e-12f);
        for (int c = 0; c < d; ++c) {
            q_s[r * d + c] *= q_inv;
            k_s[r * d + c] *= k_inv;
        }
    }
    __syncthreads();

    const float logit = expf(fminf(logits[h], 4.605170185988091f));
    const float* mask_h = use_mask ? (mask + w * N * N) : nullptr;

    // Raw scores tile.
    for (int idx = tid; idx < N * N; idx += WBLK) {
        const int r = idx / N;
        const int j = idx % N;
        const float* qr = q_s + r * d;
        const float* kj = k_s + j * d;
        float a = 0.0f;
        for (int i = 0; i < d; ++i) a += qr[i] * kj[i];
        const int64_t rel = rel_index[idx];
        const float raw_bias = rel_table[rel * num_heads + h];
        float s = a * logit + 16.0f / (1.0f + expf(-raw_bias));
        if (use_mask) s += mask_h[idx];
        s_s[idx] = s;
    }
    __syncthreads();

    // Per-row softmax in place: rows are independent so one thread per row.
    for (int r = tid; r < N; r += WBLK) {
        const float* row = s_s + r * N;
        float mx = -FLT_MAX;
        for (int j = 0; j < N; ++j) mx = fmaxf(mx, row[j]);
        float* prow = s_s + r * N;
        float sum = 0.0f;
        for (int j = 0; j < N; ++j) {
            const float value = expf(prow[j] - mx);
            prow[j] = value;
            sum += value;
        }
        const float inv = 1.0f / sum;
        for (int j = 0; j < N; ++j) prow[j] *= inv;
    }
    __syncthreads();

    // O[r][c] = sum_j P[r][j] V[j][c].
    for (int idx = tid; idx < N * d; idx += WBLK) {
        const int r = idx / d;
        const int c = idx % d;
        float acc = 0.0f;
        for (int j = 0; j < N; ++j) acc += s_s[r * N + j] * v_s[j * d + c];
        const int64_t out = (static_cast<int64_t>(wid) * N + r) * (num_heads * d) + h * d + c;
        O[out] = acc;
    }
}

torch::Tensor fmha_bias(torch::Tensor QKV, torch::Tensor q_bias, torch::Tensor v_bias,
                        torch::Tensor logits, torch::Tensor rel_table,
                        torch::Tensor rel_index, torch::Tensor mask,
                        bool use_mask, bool use_qkv_bias) {
    TORCH_CHECK(QKV.is_contiguous(), "QKV must be contiguous");
    TORCH_CHECK(QKV.scalar_type() == torch::kFloat32, "QKV must be float32");
    const int wid = QKV.size(0), win = QKV.size(1), heads = logits.numel();
    const int head_dim = QKV.size(2) / (3 * heads);
    TORCH_CHECK(win <= 512, "window tokens must be <= 512");
    TORCH_CHECK(QKV.size(2) == 3 * heads * head_dim, "invalid packed QKV width");
    torch::Tensor output = torch::empty({wid, win, heads * head_dim}, QKV.options());
    const dim3 grid(wid * heads);
    const size_t shared_bytes = static_cast<size_t>(3 * win * head_dim + win * win) * sizeof(float);
    const int mask_nw = use_mask ? static_cast<int>(mask.size(0)) : 0;
    fmha_bias_kernel<<<grid, WBLK, shared_bytes>>>(
        QKV.data_ptr<float>(),
        use_qkv_bias ? q_bias.data_ptr<float>() : nullptr,
        use_qkv_bias ? v_bias.data_ptr<float>() : nullptr,
        output.data_ptr<float>(), logits.data_ptr<float>(), rel_table.data_ptr<float>(),
        rel_index.data_ptr<int64_t>(),
        use_mask ? mask.data_ptr<float>() : nullptr,
        static_cast<int>(use_mask), mask_nw, static_cast<int>(use_qkv_bias),
        heads, win, head_dim);
    return output;
}
"""

_fmha_bias_ext = load_inline(
    name="level3_fmha_bias_musa_p30_v3",
    cpp_sources=FMHA_BIAS_SOURCE,
    functions=["cpb", "fmha_bias"],
    verbose=False,
)


def _fmha_bias(qkv, q_bias, v_bias, logit_scale, rel_table, rel_index, mask):
    use_qkv_bias = q_bias is not None
    # Disabled pointers are never dereferenced by the device kernel.  Reuse an
    # existing device tensor as their ABI placeholder instead of allocating an
    # empty tensor on every one of the twelve attention calls.
    placeholder = logit_scale
    return _fmha_bias_ext.fmha_bias(
        qkv.contiguous(), q_bias if use_qkv_bias else placeholder,
        v_bias if use_qkv_bias else placeholder, logit_scale.contiguous(),
        rel_table.contiguous(), rel_index.contiguous(),
        mask if mask is not None else placeholder,
        mask is not None,
        use_qkv_bias,
    )


def _continuous_position_bias(coords, mlp):
    return _fmha_bias_ext.cpb(
        coords.contiguous(),
        mlp[0].weight.contiguous(),
        mlp[0].bias.contiguous(),
        mlp[2].weight.contiguous(),
    )


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def window_partition(x, window_size):
    """
    Args:
        x: (B, H, W, C)
        window_size (int): window size

    Returns:
        windows: (num_windows*B, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size, H, W):
    """
    Args:
        windows: (num_windows*B, window_size, window_size, C)
        window_size (int): Window size
        H (int): Height of image
        W (int): Width of image

    Returns:
        x: (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class WindowAttention(nn.Module):
    r""" Window based multi-head self attention (W-MSA) module with relative position bias.
    It supports both of shifted and non-shifted window.

    Args:
        dim (int): Number of input channels.
        window_size (tuple[int]): The height and width of the window.
        num_heads (int): Number of attention heads.
        qkv_bias (bool, optional):  If True, add a learnable bias to query, key, value. Default: True
        attn_drop (float, optional): Dropout ratio of attention weight. Default: 0.0
        proj_drop (float, optional): Dropout ratio of output. Default: 0.0
        pretrained_window_size (tuple[int]): The height and width of the window in pre-training.
    """

    def __init__(self, dim, window_size, num_heads, qkv_bias=True, attn_drop=0., proj_drop=0.,
                 pretrained_window_size=[0, 0]):

        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.pretrained_window_size = pretrained_window_size
        self.num_heads = num_heads

        self.logit_scale = nn.Parameter(torch.log(10 * torch.ones((num_heads, 1, 1))), requires_grad=True)

        # mlp to generate continuous relative position bias
        self.cpb_mlp = nn.Sequential(nn.Linear(2, 512, bias=True),
                                     nn.ReLU(inplace=True),
                                     nn.Linear(512, num_heads, bias=False))

        # get relative_coords_table
        relative_coords_h = torch.arange(-(self.window_size[0] - 1), self.window_size[0], dtype=torch.float32)
        relative_coords_w = torch.arange(-(self.window_size[1] - 1), self.window_size[1], dtype=torch.float32)
        relative_coords_table = torch.stack(
            torch.meshgrid([relative_coords_h,
                            relative_coords_w])).permute(1, 2, 0).contiguous().unsqueeze(0)  # 1, 2*Wh-1, 2*Ww-1, 2
        if pretrained_window_size[0] > 0:
            relative_coords_table[:, :, :, 0] /= (pretrained_window_size[0] - 1)
            relative_coords_table[:, :, :, 1] /= (pretrained_window_size[1] - 1)
        else:
            relative_coords_table[:, :, :, 0] /= (self.window_size[0] - 1)
            relative_coords_table[:, :, :, 1] /= (self.window_size[1] - 1)
        relative_coords_table *= 8  # normalize to -8, 8
        relative_coords_table = torch.sign(relative_coords_table) * torch.log2(
            torch.abs(relative_coords_table) + 1.0) / np.log2(8)

        self.register_buffer("relative_coords_table", relative_coords_table)

        # get pair-wise relative position index for each token inside the window
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(dim))
            self.v_bias = nn.Parameter(torch.zeros(dim))
        else:
            self.q_bias = None
            self.v_bias = None
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        """
        Args:
            x: input features with shape of (num_windows*B, N, C)
            mask: (0/-100) mask with shape of (num_windows, Wh*Ww, Wh*Ww) or None
        The scaled-cosine window attention core (scores -> softmax -> weighted
        sum over v) runs on the hand-written MUSA `fmha_bias` kernel.
        """
        B_, N, C = x.shape
        qkv = F.linear(input=x, weight=self.qkv.weight, bias=None)

        relative_position_bias_table = _continuous_position_bias(
            self.relative_coords_table, self.cpb_mlp
        )
        x = _fmha_bias(
            qkv,
            self.q_bias,
            self.v_bias,
            self.logit_scale.view(-1),
            relative_position_bias_table,
            self.relative_position_index,
            mask,
        )
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class SwinTransformerBlock(nn.Module):
    r""" Swin Transformer Block.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resulotion.
        num_heads (int): Number of attention heads.
        window_size (int): Window size.
        shift_size (int): Shift size for SW-MSA.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float, optional): Stochastic depth rate. Default: 0.0
        act_layer (nn.Module, optional): Activation layer. Default: nn.GELU
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
        pretrained_window_size (int): Window size in pre-training.
    """

    def __init__(self, dim, input_resolution, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm, pretrained_window_size=0):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        if min(self.input_resolution) <= self.window_size:
            # if window size is larger than input resolution, we don't partition windows
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=to_2tuple(self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop,
            pretrained_window_size=to_2tuple(pretrained_window_size))

        self.drop_path = nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        if self.shift_size > 0:
            # calculate attention mask for SW-MSA
            H, W = self.input_resolution
            img_mask = torch.zeros((1, H, W, 1))  # 1 H W 1
            h_slices = (slice(0, -self.window_size),
                        slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None))
            w_slices = (slice(0, -self.window_size),
                        slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None))
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1

            mask_windows = window_partition(img_mask, self.window_size)  # nW, window_size, window_size, 1
            mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        else:
            attn_mask = None

        self.register_buffer("attn_mask", attn_mask)

    def forward(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"

        shortcut = x
        x = x.view(B, H, W, C)

        # cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        # partition windows
        x_windows = window_partition(shifted_x, self.window_size)  # nW*B, window_size, window_size, C
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)  # nW*B, window_size*window_size, C

        # W-MSA/SW-MSA
        attn_windows = self.attn(x_windows, mask=self.attn_mask)  # nW*B, window_size*window_size, C

        # merge windows
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)  # B H' W' C

        # reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x
        x = x.view(B, H * W, C)
        x = shortcut + self.drop_path(self.norm1(x))

        # FFN
        x = x + self.drop_path(self.norm2(self.mlp(x)))

        return x


class PatchMerging(nn.Module):
    r""" Patch Merging Layer.

    Args:
        input_resolution (tuple[int]): Resolution of input feature.
        dim (int): Number of input channels.
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(2 * dim)

    def forward(self, x):
        """
        x: B, H*W, C
        """
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"
        assert H % 2 == 0 and W % 2 == 0, f"x size ({H}*{W}) are not even."

        x = x.view(B, H, W, C)

        x0 = x[:, 0::2, 0::2, :]  # B H/2 W/2 C
        x1 = x[:, 1::2, 0::2, :]  # B H/2 W/2 C
        x2 = x[:, 0::2, 1::2, :]  # B H/2 W/2 C
        x3 = x[:, 1::2, 1::2, :]  # B H/2 W/2 C
        x = torch.cat([x0, x1, x2, x3], -1)  # B H/2 W/2 4*C
        x = x.view(B, -1, 4 * C)  # B H/2*W/2 4*C

        x = self.reduction(x)
        x = self.norm(x)

        return x

class BasicLayer(nn.Module):
    """ A basic Swin Transformer layer for one stage.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resolution.
        depth (int): Number of blocks.
        num_heads (int): Number of attention heads.
        window_size (int): Local window size.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
        pretrained_window_size (int): Local window size in pre-training.
    """

    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False,
                 pretrained_window_size=0):

        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        # build blocks
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(dim=dim, input_resolution=input_resolution,
                                 num_heads=num_heads, window_size=window_size,
                                 shift_size=0 if (i % 2 == 0) else window_size // 2,
                                 mlp_ratio=mlp_ratio,
                                 qkv_bias=qkv_bias,
                                 drop=drop, attn_drop=attn_drop,
                                 drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                                 norm_layer=norm_layer,
                                 pretrained_window_size=pretrained_window_size)
            for i in range(depth)])

        # patch merging layer
        if downsample is not None:
            self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x
    

class PatchEmbed(nn.Module):
    r""" Image to Patch Embedding

    Args:
        img_size (int): Image size.  Default: 224.
        patch_size (int): Patch token size. Default: 4.
        in_chans (int): Number of input image channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        B, C, H, W = x.shape
        # FIXME look at relaxing size constraints
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj(x).flatten(2).transpose(1, 2)  # B Ph*Pw C
        if self.norm is not None:
            x = self.norm(x)
        return x


class ModelNew(nn.Module):
    r""" Swin Transformer
        A PyTorch impl of : `Swin Transformer: Hierarchical Vision Transformer using Shifted Windows`  -
          https://arxiv.org/pdf/2103.14030

    Args:
        img_size (int | tuple(int)): Input image size. Default 224
        patch_size (int | tuple(int)): Patch size. Default: 4
        in_chans (int): Number of input image channels. Default: 3
        num_classes (int): Number of classes for classification head. Default: 1000
        embed_dim (int): Patch embedding dimension. Default: 96
        depths (tuple(int)): Depth of each Swin Transformer layer.
        num_heads (tuple(int)): Number of attention heads in different layers.
        window_size (int): Window size. Default: 7
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim. Default: 4
        qkv_bias (bool): If True, add a learnable bias to query, key, value. Default: True
        drop_rate (float): Dropout rate. Default: 0
        attn_drop_rate (float): Attention dropout rate. Default: 0
        drop_path_rate (float): Stochastic depth rate. Default: 0.1
        norm_layer (nn.Module): Normalization layer. Default: nn.LayerNorm.
        patch_norm (bool): If True, add normalization after patch embedding. Default: True
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False
        pretrained_window_sizes (tuple(int)): Pretrained window sizes of each layer.
    """

    def __init__(self, img_size=224, patch_size=4, in_chans=3, num_classes=1000,
                 embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
                 window_size=7, mlp_ratio=4., qkv_bias=True,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, patch_norm=True,
                 use_checkpoint=False, pretrained_window_sizes=[0, 0, 0, 0], **kwargs):
        super().__init__()

        self.num_classes = num_classes
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.patch_norm = patch_norm
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        self.mlp_ratio = mlp_ratio

        # split image into non-overlapping patches
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        self.pos_drop = nn.Dropout(p=drop_rate)

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule

        # build layers
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = BasicLayer(dim=int(embed_dim * 2 ** i_layer),
                               input_resolution=(patches_resolution[0] // (2 ** i_layer),
                                                 patches_resolution[1] // (2 ** i_layer)),
                               depth=depths[i_layer],
                               num_heads=num_heads[i_layer],
                               window_size=window_size,
                               mlp_ratio=self.mlp_ratio,
                               qkv_bias=qkv_bias,
                               drop=drop_rate, attn_drop=attn_drop_rate,
                               drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                               norm_layer=norm_layer,
                               downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
                               use_checkpoint=use_checkpoint,
                               pretrained_window_size=pretrained_window_sizes[i_layer])
            self.layers.append(layer)

        self.norm = norm_layer(self.num_features)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity()

    def forward_features(self, x):
        x = self.patch_embed(x)
        x = self.pos_drop(x)

        for layer in self.layers:
            x = layer(x)

        x = self.norm(x)  # B L C
        x = self.avgpool(x.transpose(1, 2))  # B C 1
        x = torch.flatten(x, 1)
        return x

    def forward(self, x):
        x = self.forward_features(x)
        x = self.head(x)
        return x

batch_size = 10
image_size = 224

def get_inputs():
    return [torch.rand(batch_size, 3, image_size, image_size)]

def get_init_inputs():
    return []
