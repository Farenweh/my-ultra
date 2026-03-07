# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Utility functions for neural network modules."""

import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from ultralytics.utils.checks import IS_ASCEND

__all__ = "inverse_sigmoid", "multi_scale_deformable_attn_pytorch"


class RGBNormalize(nn.Module):
    """按预训练权重的通道统计量标准化 [0, 1] RGB，不改变其他分支共享的原图。"""

    def __init__(self, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        super().__init__()
        # 常量随模型迁移设备和精度，无需给已有 state_dict 增加键。
        self._mean, self._std = tuple(mean), tuple(std)
        self.register_buffer("mean", torch.tensor(mean).view(3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(3, 1, 1), persistent=False)

    def _apply(self, fn, *args, **kwargs):
        """从原始常量恢复目标精度，避免 EMA 保存为 FP16 再加载时永久舍入均值和标准差。"""
        dtype = self.mean.dtype
        super()._apply(fn, *args, **kwargs)
        if self.mean.dtype != dtype:
            self.mean = self.mean.new_tensor(self._mean).view(3, 1, 1)
            self.std = self.std.new_tensor(self._std).view(3, 1, 1)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"标准化要求 BCHW 三通道 RGB 输入，实际形状为 {tuple(x.shape)}")
        if not torch.is_floating_point(x):
            raise TypeError(f"标准化要求 [0, 1] 浮点输入，实际类型为 {x.dtype}")
        return (x - self.mean.to(x.dtype)) / self.std.to(x.dtype)


def _get_clones(module, n):
    """Create a list of cloned modules from the given module.

    Args:
        module (nn.Module): The module to be cloned.
        n (int): Number of clones to create.

    Returns:
        (nn.ModuleList): A ModuleList containing n clones of the input module.

    Examples:
        >>> import torch.nn as nn
        >>> layer = nn.Linear(10, 10)
        >>> clones = _get_clones(layer, 3)
        >>> len(clones)
        3
    """
    return nn.ModuleList([copy.deepcopy(module) for _ in range(n)])


def bias_init_with_prob(prior_prob=0.01):
    """Initialize conv/fc bias value according to a given probability value.

    This function calculates the bias initialization value based on a prior probability using the inverse sigmoid
    (logit) function. It's commonly used in object detection models to initialize classification layers with a specific
    positive prediction probability.

    Args:
        prior_prob (float, optional): Prior probability for bias initialization.

    Returns:
        (float): Bias initialization value calculated from the prior probability.

    Examples:
        >>> bias = bias_init_with_prob(0.01)
        >>> print(f"Bias initialization value: {bias:.4f}")
        Bias initialization value: -4.5951
    """
    return float(-np.log((1 - prior_prob) / prior_prob))  # return bias_init


def inverse_sigmoid(x, eps=1e-5):
    """Calculate the inverse sigmoid function for a tensor.

    This function applies the inverse of the sigmoid function to a tensor, which is useful in various neural network
    operations, particularly in attention mechanisms and coordinate transformations.

    Args:
        x (torch.Tensor): Input tensor with values in range [0, 1]; values outside this range are clamped.
        eps (float, optional): Small epsilon value to prevent numerical instability.

    Returns:
        (torch.Tensor): Tensor after applying the inverse sigmoid function.

    Examples:
        >>> import torch
        >>> x = torch.tensor([0.2, 0.5, 0.8])
        >>> inverse_sigmoid(x)
        tensor([-1.3863,  0.0000,  1.3863])
    """
    x = x.clamp(min=0, max=1)
    x1 = x.clamp(min=eps)
    x2 = (1 - x).clamp(min=eps)
    return torch.log(x1 / x2)


def multi_scale_deformable_attn_pytorch(
    value: torch.Tensor,
    value_spatial_shapes: list,
    sampling_locations: torch.Tensor,
    attention_weights: torch.Tensor,
    _fastpath_cache: dict | None = None,
) -> torch.Tensor:
    """统一执行可变形注意力，单尺度和多尺度共享同一入口。

    Folds the (num_levels, num_points) axes into a single num_total_points axis so every traced tensor stays at rank <=
    5, the maximum rank supported by CoreML's MIL converter. Numerically equivalent to the rank-6 reference
    implementation on CUDA and CPU.

    Args:
        value (torch.Tensor): Value tensor with shape (bs, num_keys, num_heads, embed_dims).
        value_spatial_shapes (list): Per-level spatial shapes as [(H_0, W_0), ..., (H_{L-1}, W_{L-1})].
        sampling_locations (torch.Tensor): Sampling locations with shape (bs, num_queries, num_heads, num_levels *
            num_points, 2).
        attention_weights (torch.Tensor): Attention weights with shape (bs, num_queries, num_heads, num_levels *
            num_points).
        _fastpath_cache (dict, optional): Private per-MSDeformAttn metadata cache.

    Returns:
        (torch.Tensor): Output tensor with shape (bs, num_queries, num_heads * embed_dims).

    References:
        https://github.com/IDEA-Research/detrex/blob/main/detrex/layers/multi_scale_deform_attn.py
    """
    bs, _, num_heads, embed_dims = value.shape
    _, num_queries, _, num_total_points, _ = sampling_locations.shape
    num_levels = len(value_spatial_shapes)
    if num_levels == 0 or num_total_points == 0:
        raise ValueError("MSDA 至少需要一个特征尺度和一个采样点。")
    if num_total_points % num_levels:
        raise ValueError(f"num_total_points={num_total_points} must be divisible by num_levels={num_levels}.")
    num_points = num_total_points // num_levels
    if IS_ASCEND and value.device.type == "npu":
        from mmcv.ops import multi_scale_deformable_attn_npu

        return multi_scale_deformable_attn_npu(
            value,
            value_spatial_shapes,
            sampling_locations.reshape(bs, num_queries, num_heads, num_levels, num_points, 2),
            attention_weights.reshape(bs, num_queries, num_heads, num_levels, num_points),
            metadata_cache=_fastpath_cache,
        )

    # (bs, num_keys, num_heads, embed_dims) -> tuple of (bs*num_heads, embed_dims, H*W) per level
    value_list = value.permute(0, 2, 3, 1).flatten(0, 1).split([h * w for h, w in value_spatial_shapes], dim=-1)
    # Map to grid_sample coords in [-1, 1] and split per level: tuple of (bs*num_heads, num_queries, num_points, 2)
    sampling_grids = (2 * sampling_locations - 1).permute(0, 2, 1, 3, 4).flatten(0, 1).split(num_points, dim=-2)

    sampling_value_list = []
    for level, (h, w) in enumerate(value_spatial_shapes):
        value_l = value_list[level].reshape(bs * num_heads, embed_dims, h, w)
        sampling_value_list.append(
            F.grid_sample(value_l, sampling_grids[level], mode="bilinear", padding_mode="zeros", align_corners=False)
        )
    attention_weights = attention_weights.permute(0, 2, 1, 3).reshape(bs * num_heads, 1, num_queries, num_total_points)
    output = (
        (torch.cat(sampling_value_list, dim=-1) * attention_weights)
        .sum(-1)
        .view(bs, num_heads * embed_dims, num_queries)
    )
    output = output.transpose(1, 2).contiguous()
    return output
