# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Transformer modules."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.init import constant_, trunc_normal_, xavier_uniform_

from ultralytics.utils.attention import select_npu_attention_backend
from ultralytics.utils.checks import IS_ASCEND
from ultralytics.utils.torch_utils import TORCH_1_11, TORCH_2_4

from .conv import Conv
from .third_party.dinov3.dinov3.layers import LayerScale, RopePositionEmbedding, SelfAttentionBlock
from .utils import _get_clones, multi_scale_deformable_attn_pytorch

__all__ = (
    "AIFI",
    "MLP",
    "DeformableTransformerEncoder",
    "DeformableTransformerEncoderLayer",
    "DeformableTransformerDecoder",
    "DeformableTransformerDecoderLayer",
    "DeformableQueryFeatureDecoder",
    "DeformableQueryFeatureDecoderLayer",
    "LayerNorm2d",
    "MLPBlock",
    "MSDeformAttn",
    "TransformerBlock",
    "TransformerEncoderLayer",
    "TransformerLayer",
)


class TransformerEncoderLayer(nn.Module):
    """A single layer of the transformer encoder.

    This class implements a standard transformer encoder layer with multi-head attention and feedforward network,
    supporting both pre-normalization and post-normalization configurations.

    Attributes:
        ma (nn.MultiheadAttention): Multi-head attention module.
        fc1 (nn.Linear): First linear layer in the feedforward network.
        fc2 (nn.Linear): Second linear layer in the feedforward network.
        norm1 (nn.LayerNorm): Layer normalization after attention.
        norm2 (nn.LayerNorm): Layer normalization after feedforward network.
        dropout (nn.Dropout): Dropout layer for the feedforward network.
        dropout1 (nn.Dropout): Dropout layer after attention.
        dropout2 (nn.Dropout): Dropout layer after feedforward network.
        act (nn.Module): Activation function.
        normalize_before (bool): Whether to apply normalization before attention and feedforward.
    """

    def __init__(
        self,
        c1: int,
        cm: int = 2048,
        num_heads: int = 8,
        dropout: float = 0.0,
        act: nn.Module | None = None,
        normalize_before: bool = False,
    ):
        """Initialize the TransformerEncoderLayer with specified parameters.

        Args:
            c1 (int): Input dimension.
            cm (int): Hidden dimension in the feedforward network.
            num_heads (int): Number of attention heads.
            dropout (float): Dropout probability.
            act (nn.Module, optional): Activation function. Defaults to nn.GELU() if None.
            normalize_before (bool): Whether to apply normalization before attention and feedforward.
        """
        super().__init__()
        from ...utils.torch_utils import TORCH_1_9

        if not TORCH_1_9:
            raise ModuleNotFoundError(
                "TransformerEncoderLayer() requires torch>=1.9 to use nn.MultiheadAttention(batch_first=True)."
            )
        self.ma = nn.MultiheadAttention(c1, num_heads, dropout=dropout, batch_first=True)
        # Implementation of Feedforward model
        self.fc1 = nn.Linear(c1, cm)
        self.fc2 = nn.Linear(cm, c1)

        self.norm1 = nn.LayerNorm(c1)
        self.norm2 = nn.LayerNorm(c1)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.act = nn.GELU() if act is None else act
        self.normalize_before = normalize_before

    @staticmethod
    def with_pos_embed(tensor: torch.Tensor, pos: torch.Tensor | None = None) -> torch.Tensor:
        """Add position embeddings to the tensor if provided."""
        return tensor if pos is None else tensor + pos

    def forward_post(
        self,
        src: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        src_key_padding_mask: torch.Tensor | None = None,
        pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Perform forward pass with post-normalization.

        Args:
            src (torch.Tensor): Input tensor.
            src_mask (torch.Tensor, optional): Mask for the src sequence.
            src_key_padding_mask (torch.Tensor, optional): Mask for the src keys per batch.
            pos (torch.Tensor, optional): Positional encoding.

        Returns:
            (torch.Tensor): Output tensor after attention and feedforward.
        """
        q = k = self.with_pos_embed(src, pos)
        src2 = self.ma(q, k, value=src, attn_mask=src_mask, key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.fc2(self.dropout(self.act(self.fc1(src))))
        src = src + self.dropout2(src2)
        return self.norm2(src)

    def forward_pre(
        self,
        src: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        src_key_padding_mask: torch.Tensor | None = None,
        pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Perform forward pass with pre-normalization.

        Args:
            src (torch.Tensor): Input tensor.
            src_mask (torch.Tensor, optional): Mask for the src sequence.
            src_key_padding_mask (torch.Tensor, optional): Mask for the src keys per batch.
            pos (torch.Tensor, optional): Positional encoding.

        Returns:
            (torch.Tensor): Output tensor after attention and feedforward.
        """
        src2 = self.norm1(src)
        q = k = self.with_pos_embed(src2, pos)
        src2 = self.ma(q, k, value=src2, attn_mask=src_mask, key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src2 = self.norm2(src)
        src2 = self.fc2(self.dropout(self.act(self.fc1(src2))))
        return src + self.dropout2(src2)

    def forward(
        self,
        src: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        src_key_padding_mask: torch.Tensor | None = None,
        pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward propagate the input through the encoder module.

        Args:
            src (torch.Tensor): Input tensor.
            src_mask (torch.Tensor, optional): Mask for the src sequence.
            src_key_padding_mask (torch.Tensor, optional): Mask for the src keys per batch.
            pos (torch.Tensor, optional): Positional encoding.

        Returns:
            (torch.Tensor): Output tensor after transformer encoder layer.
        """
        if self.normalize_before:
            return self.forward_pre(src, src_mask, src_key_padding_mask, pos)
        return self.forward_post(src, src_mask, src_key_padding_mask, pos)


class AIFI(TransformerEncoderLayer):
    """AIFI transformer layer for 2D data with positional embeddings.

    This class extends TransformerEncoderLayer to work with 2D feature maps by adding 2D sine-cosine positional
    embeddings and handling the spatial dimensions appropriately.
    """

    def __init__(
        self,
        c1: int,
        cm: int = 2048,
        num_heads: int = 8,
        dropout: float = 0,
        act: nn.Module | None = None,
        normalize_before: bool = False,
    ):
        """Initialize the AIFI instance with specified parameters.

        Args:
            c1 (int): Input dimension.
            cm (int): Hidden dimension in the feedforward network.
            num_heads (int): Number of attention heads.
            dropout (float): Dropout probability.
            act (nn.Module, optional): Activation function. Defaults to nn.GELU() if None.
            normalize_before (bool): Whether to apply normalization before attention and feedforward.
        """
        super().__init__(c1, cm, num_heads, dropout, act, normalize_before)
        self._cached_pos_embed_key = None
        self._cached_pos_embed = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for the AIFI transformer layer.

        Args:
            x (torch.Tensor): Input tensor with shape [B, C, H, W].

        Returns:
            (torch.Tensor): Output tensor with shape [B, C, H, W].
        """
        c, h, w = x.shape[1:]
        if not hasattr(self, "_cached_pos_embed_key"):
            self._cached_pos_embed_key = None
        if not hasattr(self, "_cached_pos_embed"):
            self._cached_pos_embed = None
        if torch.jit.is_tracing():
            pos_embed = self.build_2d_sincos_position_embedding(w, h, c, like=x).to(dtype=x.dtype)
        else:
            pos_key = (w, h, c)
            if self._cached_pos_embed_key != pos_key or self._cached_pos_embed is None:
                self._cached_pos_embed_key = pos_key
                self._cached_pos_embed = self.build_2d_sincos_position_embedding(w, h, c, device=x.device).to(
                    dtype=x.dtype
                )
            else:
                self._cached_pos_embed = self._cached_pos_embed.to(device=x.device, dtype=x.dtype)
            pos_embed = self._cached_pos_embed
        # Flatten [B, C, H, W] to [B, HxW, C]
        x = super().forward(x.flatten(2).permute(0, 2, 1), pos=pos_embed)
        return x.permute(0, 2, 1).view([-1, c, h, w]).contiguous()

    @staticmethod
    def build_2d_sincos_position_embedding(
        w: int, h: int, embed_dim: int = 256, temperature: float = 10000.0, device=None, *, like: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Build 2D sine-cosine position embedding.

        Args:
            w (int): Width of the feature map.
            h (int): Height of the feature map.
            embed_dim (int): Embedding dimension.
            temperature (float): Temperature for the sine/cosine functions.
            like (torch.Tensor): Tensor whose device the embedding grids are built on.

        Returns:
            (torch.Tensor): Position embedding with shape [1, h*w, embed_dim].
        """
        assert embed_dim % 4 == 0, "Embed dimension must be divisible by 4 for 2D sin-cos position embedding"
        # type_as inherits the runtime device in traces, unlike a device= literal; fp32 seed keeps sin/cos exact
        if like is None:
            like = torch.empty(0, device=device)
        like = like.new_zeros(1, dtype=torch.float32)
        grid_w = torch.arange(w).type_as(like)
        grid_h = torch.arange(h).type_as(like)
        # Tokens are flattened row-major from [B, C, H, W], so the grid must be (h, w)
        grid_h, grid_w = torch.meshgrid(grid_h, grid_w, indexing="ij") if TORCH_1_11 else torch.meshgrid(grid_h, grid_w)
        pos_dim = embed_dim // 4
        omega = torch.arange(pos_dim).type_as(like) / pos_dim
        omega = 1.0 / (temperature**omega)

        # Pin matmul to fp32 for CoreML export: fp16 sin/cos on integer-derived positions accumulates visible error.
        out_w = grid_w.flatten()[..., None].float() @ omega[None]
        out_h = grid_h.flatten()[..., None].float() @ omega[None]

        # Row encoding first keeps square inputs identical to the original layout
        return torch.cat([torch.sin(out_h), torch.cos(out_h), torch.sin(out_w), torch.cos(out_w)], 1)[None]


class TransformerLayer(nn.Module):
    """Transformer layer https://arxiv.org/abs/2010.11929 (LayerNorm layers removed for better performance)."""

    def __init__(self, c: int, num_heads: int):
        """Initialize a self-attention mechanism using linear transformations and multi-head attention.

        Args:
            c (int): Input and output channel dimension.
            num_heads (int): Number of attention heads.
        """
        super().__init__()
        self.q = nn.Linear(c, c, bias=False)
        self.k = nn.Linear(c, c, bias=False)
        self.v = nn.Linear(c, c, bias=False)
        self.ma = nn.MultiheadAttention(embed_dim=c, num_heads=num_heads)
        self.fc1 = nn.Linear(c, c, bias=False)
        self.fc2 = nn.Linear(c, c, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply a transformer block to the input x and return the output.

        Args:
            x (torch.Tensor): Input tensor with shape (seq_len, batch, c).

        Returns:
            (torch.Tensor): Output tensor after transformer layer.
        """
        x = self.ma(self.q(x), self.k(x), self.v(x))[0] + x
        return self.fc2(self.fc1(x)) + x


class TransformerBlock(nn.Module):
    """Vision Transformer block based on https://arxiv.org/abs/2010.11929.

    This class implements a complete transformer block with optional convolution layer for channel adjustment, learnable
    position embedding, and multiple transformer layers.

    Attributes:
        conv (Conv, optional): Convolution layer if input and output channels differ.
        linear (nn.Linear): Learnable position embedding.
        tr (nn.Sequential): Sequential container of transformer layers.
        c2 (int): Output channel dimension.
    """

    def __init__(self, c1: int, c2: int, num_heads: int, num_layers: int):
        """Initialize a Transformer module with position embedding and specified number of heads and layers.

        Args:
            c1 (int): Input channel dimension.
            c2 (int): Output channel dimension.
            num_heads (int): Number of attention heads.
            num_layers (int): Number of transformer layers.
        """
        super().__init__()
        self.conv = None
        if c1 != c2:
            self.conv = Conv(c1, c2)
        self.linear = nn.Linear(c2, c2)  # learnable position embedding
        self.tr = nn.Sequential(*(TransformerLayer(c2, num_heads) for _ in range(num_layers)))
        self.c2 = c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward propagate the input through the transformer block.

        Args:
            x (torch.Tensor): Input tensor with shape [b, c1, h, w].

        Returns:
            (torch.Tensor): Output tensor with shape [b, c2, h, w].
        """
        if self.conv is not None:
            x = self.conv(x)
        b, _, h, w = x.shape
        p = x.flatten(2).permute(2, 0, 1)
        return self.tr(p + self.linear(p)).permute(1, 2, 0).reshape(b, self.c2, h, w)


class MLPBlock(nn.Module):
    """A single block of a multi-layer perceptron."""

    def __init__(self, embedding_dim: int, mlp_dim: int, act=nn.GELU):
        """Initialize the MLPBlock with specified embedding dimension, MLP dimension, and activation function.

        Args:
            embedding_dim (int): Input and output dimension.
            mlp_dim (int): Hidden dimension.
            act (type): Activation function class.
        """
        super().__init__()
        self.lin1 = nn.Linear(embedding_dim, mlp_dim)
        self.lin2 = nn.Linear(mlp_dim, embedding_dim)
        self.act = act()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for the MLPBlock.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after MLP block.
        """
        return self.lin2(self.act(self.lin1(x)))


class MLP(nn.Module):
    """A simple multi-layer perceptron (also called FFN).

    This class implements a configurable MLP with multiple linear layers, activation functions, and optional sigmoid
    output activation.

    Attributes:
        num_layers (int): Number of layers in the MLP.
        layers (nn.ModuleList): List of linear layers.
        sigmoid (bool): Whether to apply sigmoid to the output.
        act (nn.Module): Activation function.
        residual (bool): Whether to add the input to the output.
        out_norm (nn.Module): Normalization layer applied to the output (nn.Identity if not provided).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int,
        act=nn.ReLU,
        sigmoid: bool = False,
        residual: bool = False,
        out_norm: nn.Module | None = None,
    ):
        """Initialize the MLP with specified input, hidden, output dimensions and number of layers.

        Args:
            input_dim (int): Input dimension.
            hidden_dim (int): Hidden dimension.
            output_dim (int): Output dimension.
            num_layers (int): Number of layers.
            act (type): Activation function class.
            sigmoid (bool): Whether to apply sigmoid to the output.
            residual (bool): Whether to use residual connections.
            out_norm (nn.Module, optional): Normalization layer for the output.
        """
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim, *h], [*h, output_dim]))
        self.sigmoid = sigmoid
        self.act = act()
        if residual and input_dim != output_dim:
            raise ValueError("residual is only supported if input_dim == output_dim")
        self.residual = residual
        # whether to apply a normalization layer to the output
        assert isinstance(out_norm, nn.Module) or out_norm is None
        self.out_norm = out_norm or nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for the entire MLP.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after MLP.
        """
        orig_x = x
        for i, layer in enumerate(self.layers):
            x = getattr(self, "act", nn.ReLU())(layer(x)) if i < self.num_layers - 1 else layer(x)
        if getattr(self, "residual", False):
            x = x + orig_x
        x = getattr(self, "out_norm", nn.Identity())(x)
        return x.sigmoid() if getattr(self, "sigmoid", False) else x


class LayerNorm2d(nn.Module):
    """2D Layer Normalization module inspired by Detectron2 and ConvNeXt implementations.

    This class implements layer normalization for 2D feature maps, normalizing across the channel dimension while
    preserving spatial dimensions.

    Attributes:
        weight (nn.Parameter): Learnable scale parameter.
        bias (nn.Parameter): Learnable bias parameter.
        eps (float): Small constant for numerical stability.

    References:
        https://github.com/facebookresearch/detectron2/blob/main/detectron2/layers/batch_norm.py
        https://github.com/facebookresearch/ConvNeXt/blob/main/models/convnext.py
    """

    def __init__(self, num_channels: int, eps: float = 1e-6):
        """Initialize LayerNorm2d with the given parameters.

        Args:
            num_channels (int): Number of channels in the input.
            eps (float): Small constant for numerical stability.
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform forward pass for 2D layer normalization.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Normalized output tensor.
        """
        return F.layer_norm(x.permute(0, 2, 3, 1), x.shape[1:2], self.weight, self.bias, self.eps).permute(0, 3, 1, 2)


class MSDeformAttn(nn.Module):
    """Multiscale Deformable Attention Module based on Deformable-DETR and PaddleDetection implementations.

    This module implements multiscale deformable attention that can attend to features at multiple scales with learnable
    sampling locations and attention weights.

    Attributes:
        im2col_step (int): Step size for im2col operations.
        d_model (int): Model dimension.
        n_levels (int): Number of feature levels.
        n_heads (int): Number of attention heads.
        n_points (int): Number of sampling points per attention head per feature level.
        sampling_offsets (nn.Linear): Linear layer for generating sampling offsets.
        attention_weights (nn.Linear): Linear layer for generating attention weights.
        value_proj (nn.Linear): Linear layer for projecting values.
        output_proj (nn.Linear): Linear layer for projecting output.

    References:
        https://github.com/fundamentalvision/Deformable-DETR/blob/main/models/ops/modules/ms_deform_attn.py
    """

    def __init__(self, d_model: int = 256, n_levels: int = 4, n_heads: int = 8, n_points: int = 4):
        """Initialize MSDeformAttn with the given parameters.

        Args:
            d_model (int): Model dimension.
            n_levels (int): Number of feature levels.
            n_heads (int): Number of attention heads.
            n_points (int): Number of sampling points per attention head per feature level.
        """
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model must be divisible by n_heads, but got {d_model} and {n_heads}")
        self.im2col_step = 64

        self.d_model = d_model
        self.n_levels = n_levels
        self.n_heads = n_heads
        self.n_points = n_points

        self.sampling_offsets = nn.Linear(d_model, n_heads * n_levels * n_points * 2)
        self.attention_weights = nn.Linear(d_model, n_heads * n_levels * n_points)
        self.value_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, d_model)
        self._msda_fastpath_cache = {}
        self._cached_value_shapes = None
        self._cached_offset_normalizer = None

        self._reset_parameters()

    def _apply(self, fn):
        """Discard device-bound metadata before applying a module transform."""
        self._ensure_runtime_caches()
        self._msda_fastpath_cache.clear()
        self._cached_value_shapes = None
        self._cached_offset_normalizer = None
        return super()._apply(fn)

    def _ensure_runtime_caches(self) -> None:
        """为旧checkpoint中不存在的非持久运行时缓存补齐实例字段。"""
        if not hasattr(self, "_msda_fastpath_cache"):
            self._msda_fastpath_cache = {}
        if not hasattr(self, "_cached_value_shapes"):
            self._cached_value_shapes = None
        if not hasattr(self, "_cached_offset_normalizer"):
            self._cached_offset_normalizer = None

    def _reset_parameters(self):
        """Reset module parameters."""
        constant_(self.sampling_offsets.weight.data, 0.0)
        thetas = torch.arange(self.n_heads, dtype=torch.float32) * (2.0 * math.pi / self.n_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (
            (grid_init / grid_init.abs().max(-1, keepdim=True)[0])
            .view(self.n_heads, 1, 1, 2)
            .repeat(1, self.n_levels, self.n_points, 1)
        )
        for i in range(self.n_points):
            grid_init[:, :, i, :] *= i + 1
        with torch.no_grad():
            self.sampling_offsets.bias = nn.Parameter(grid_init.view(-1))
        constant_(self.attention_weights.weight.data, 0.0)
        constant_(self.attention_weights.bias.data, 0.0)
        xavier_uniform_(self.value_proj.weight.data)
        constant_(self.value_proj.bias.data, 0.0)
        xavier_uniform_(self.output_proj.weight.data)
        constant_(self.output_proj.bias.data, 0.0)

    def forward(
        self,
        query: torch.Tensor,
        refer_bbox: torch.Tensor,
        value: torch.Tensor,
        value_shapes: list,
        value_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Perform forward pass for multiscale deformable attention.

        Args:
            query (torch.Tensor): Query tensor with shape [bs, query_length, C].
            refer_bbox (torch.Tensor): Reference points or boxes with shape [bs, query_length, 1, 2 or 4] for decoder
                use, or [bs, query_length, n_levels, 2] for encoder use. Values are in [0, 1] with top-left (0, 0)
                and bottom-right (1, 1). The size-1 level axis broadcasts across n_levels.
            value (torch.Tensor): Value tensor with shape [bs, value_length, C].
            value_shapes (list): List with shape [n_levels, 2], [(H_0, W_0), (H_1, W_1), ..., (H_{L-1}, W_{L-1})].
            value_mask (torch.Tensor, optional): Mask tensor with shape [bs, value_length], True for padding elements,
                False for non-padding elements.

        Returns:
            (torch.Tensor): Output tensor with shape [bs, Length_{query}, C].

        References:
            https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/transformers/deformable_transformer.py
        """
        if len(value_shapes) != self.n_levels:
            raise ValueError("特征尺度数必须与注意力层配置一致。")
        self._ensure_runtime_caches()
        bs, len_q = query.shape[:2]
        len_v = value.shape[1]
        assert sum(s[0] * s[1] for s in value_shapes) == len_v

        value = self.value_proj(value)
        if value_mask is not None:
            if IS_ASCEND and value.device.type == "npu":
                value = value * (~value_mask[..., None]).to(value.dtype)
            else:
                value = value.masked_fill(value_mask[..., None], float(0))
        value = value.view(bs, len_v, self.n_heads, self.d_model // self.n_heads)
        # Fold (n_levels, n_points) into one axis so every traced tensor stays at rank <= 5 (required for CoreML
        # export). Decoder reference points use one level axis, while encoder reference points provide n_levels.
        n_total_points = self.n_levels * self.n_points
        sampling_offsets = self.sampling_offsets(query).view(bs, len_q, self.n_heads, n_total_points, 2)
        attention_weights = self.attention_weights(query).view(bs, len_q, self.n_heads, n_total_points)
        attention_weights = F.softmax(attention_weights, -1)
        num_points = refer_bbox.shape[-1]
        if num_points == 2:
            num_reference_levels = refer_bbox.shape[-2]
            if num_reference_levels not in {1, self.n_levels}:
                raise ValueError(
                    f"Reference points must have 1 or {self.n_levels} levels, but got {num_reference_levels}."
                )
            value_shapes_tuple = tuple((int(h), int(w)) for h, w in value_shapes)
            if (
                self._cached_value_shapes != value_shapes_tuple
                or self._cached_offset_normalizer is None
                or self._cached_offset_normalizer.dtype != query.dtype
                or self._cached_offset_normalizer.device != query.device
            ):
                self._cached_value_shapes = value_shapes_tuple
                with torch.inference_mode(False), torch.no_grad():
                    self._cached_offset_normalizer = (
                        torch.as_tensor(value_shapes_tuple, dtype=query.dtype, device=query.device)
                        .flip(-1)[:, None, :]
                        .expand(-1, self.n_points, -1)
                        .reshape(n_total_points, 2)
                    )
            offset_normalizer = self._cached_offset_normalizer
            sampling_offsets = sampling_offsets / offset_normalizer
            if num_reference_levels == 1:
                sampling_locations = refer_bbox[:, :, None, :, :] + sampling_offsets
            else:
                reference_points = (
                    refer_bbox[:, :, None, :, None, :]
                    .expand(-1, -1, self.n_heads, -1, self.n_points, -1)
                    .reshape(bs, len_q, self.n_heads, n_total_points, 2)
                )
                sampling_locations = reference_points + sampling_offsets
        elif num_points == 4:
            sampling_locations = (
                refer_bbox[:, :, None, :, :2] + sampling_offsets / self.n_points * refer_bbox[:, :, None, :, 2:] * 0.5
            )
        else:
            raise ValueError(f"Last dim of reference_points must be 2 or 4, but got {num_points}.")
        output = multi_scale_deformable_attn_pytorch(
            value,
            value_shapes,
            sampling_locations,
            attention_weights,
            self._msda_fastpath_cache,
        )
        return self.output_proj(output)


class DeformableTransformerEncoderLayer(nn.Module):
    """Single multiscale deformable transformer encoder layer."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        d_ffn: int = 1024,
        dropout: float = 0.0,
        act: nn.Module = nn.ReLU(),
        n_levels: int = 4,
        n_points: int = 4,
    ):
        """Initialize a deformable encoder layer."""
        super().__init__()
        self.self_attn = MSDeformAttn(d_model, n_levels, n_heads, n_points)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        self.linear1 = nn.Linear(d_model, d_ffn)
        self.act = act
        self.dropout2 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout3 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

    @staticmethod
    def with_pos_embed(tensor: torch.Tensor, pos: torch.Tensor | None) -> torch.Tensor:
        """Add positional embeddings to the input tensor, if provided."""
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, src: torch.Tensor) -> torch.Tensor:
        """Run the feed-forward network."""
        src2 = self.linear2(self.dropout2(self.act(self.linear1(src))))
        src = src + self.dropout3(src2)
        return self.norm2(src)

    def forward(
        self,
        src: torch.Tensor,
        shapes: list,
        reference_points: torch.Tensor,
        pos: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run deformable self-attention followed by FFN."""
        src2 = self.self_attn(self.with_pos_embed(src, pos), reference_points, src, shapes, padding_mask)
        src = self.norm1(src + self.dropout1(src2))
        return self.forward_ffn(src)


class DeformableTransformerEncoder(nn.Module):
    """Multiscale deformable transformer encoder for BCHW feature map lists."""

    def __init__(
        self,
        ch: list[int],
        hidden_dim: int = 256,
        num_layers: int = 6,
        n_heads: int = 8,
        d_ffn: int = 1024,
        dropout: float = 0.0,
        n_points: int = 4,
        act: nn.Module = nn.ReLU(),
    ):
        """Initialize the encoder with per-level input projections and deformable encoder layers."""
        super().__init__()
        if not isinstance(ch, (list, tuple)):
            raise TypeError(f"DeformableTransformerEncoder expects a list of input channels, but got {type(ch)}.")
        self.hidden_dim = hidden_dim
        self.n_levels = len(ch)
        self.input_proj = nn.ModuleList(
            nn.Sequential(nn.Conv2d(c, hidden_dim, 1, bias=False), nn.BatchNorm2d(hidden_dim)) for c in ch
        )
        encoder_layer = DeformableTransformerEncoderLayer(
            hidden_dim, n_heads, d_ffn, dropout, act, self.n_levels, n_points
        )
        self.layers = _get_clones(encoder_layer, num_layers)

    @staticmethod
    def _get_reference_points(shapes: list[list[int]], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        """Build normalized per-level grid reference points with shape (1, total_tokens, n_levels, 2)."""
        reference_points = []
        for h, w in shapes:
            ref_y, ref_x = (
                torch.meshgrid(
                    torch.linspace(0.5, h - 0.5, h, dtype=dtype, device=device),
                    torch.linspace(0.5, w - 0.5, w, dtype=dtype, device=device),
                    indexing="ij",
                )
                if TORCH_1_11
                else torch.meshgrid(
                    torch.linspace(0.5, h - 0.5, h, dtype=dtype, device=device),
                    torch.linspace(0.5, w - 0.5, w, dtype=dtype, device=device),
                )
            )
            reference_points.append(torch.stack((ref_x.reshape(-1) / w, ref_y.reshape(-1) / h), -1))
        return torch.cat(reference_points, 0)[None, :, None, :].expand(-1, -1, len(shapes), -1)

    def _flatten_features(self, x: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, list[list[int]]]:
        """Project feature maps and flatten them into source and position token sequences."""
        srcs, pos_embeds, shapes = [], [], []
        for proj, feat in zip(self.input_proj, x):
            src = proj(feat)
            h, w = src.shape[-2:]
            shapes.append([h, w])
            srcs.append(src.flatten(2).permute(0, 2, 1))
            pos = AIFI.build_2d_sincos_position_embedding(w, h, self.hidden_dim, like=src)
            pos_embeds.append(pos.to(device=src.device, dtype=src.dtype))
        return torch.cat(srcs, 1), torch.cat(pos_embeds, 1), shapes

    def forward(self, x: list[torch.Tensor]) -> list[torch.Tensor]:
        """Encode a list of multiscale feature maps and return feature maps with unchanged spatial shapes."""
        if not isinstance(x, list):
            raise TypeError(f"DeformableTransformerEncoder expects a list of feature maps, but got {type(x)}.")
        if len(x) != self.n_levels:
            raise ValueError(f"Expected {self.n_levels} feature levels, but got {len(x)}.")

        src, pos, shapes = self._flatten_features(x)
        reference_points = self._get_reference_points(shapes, src.dtype, src.device).expand(src.shape[0], -1, -1, -1)
        for layer in self.layers:
            src = layer(src, shapes, reference_points, pos)

        outputs, start = [], 0
        for h, w in shapes:
            tokens = h * w
            output = src[:, start : start + tokens].transpose(1, 2).reshape(src.shape[0], self.hidden_dim, h, w)
            outputs.append(output.contiguous())
            start += tokens
        return outputs


class DeformableQueryFeatureDecoderLayer(nn.Module):
    """对查询网格依次执行可变形自注意力、交叉注意力和前馈网络。"""

    def __init__(
        self,
        hidden_dim: int = 256,
        n_heads: int = 8,
        d_ffn: int = 1024,
        dropout: float = 0.0,
        n_points: int = 4,
    ):
        super().__init__()
        self.self_attn = MSDeformAttn(hidden_dim, 1, n_heads, n_points)
        self.cross_attn = MSDeformAttn(hidden_dim, 1, n_heads, n_points)
        self.linear1 = nn.Linear(hidden_dim, d_ffn)
        self.linear2 = nn.Linear(d_ffn, hidden_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.dropout4 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        query_shape: list[int],
        memory_shape: list[int],
        reference_points: torch.Tensor,
        query_pos: torch.Tensor,
    ) -> torch.Tensor:
        """在同一归一化图像坐标系中读取查询特征图和记忆特征图。"""
        attended = self.self_attn(query + query_pos, reference_points, query, [query_shape])
        query = self.norm1(query + self.dropout1(attended))
        attended = self.cross_attn(query + query_pos, reference_points, memory, [memory_shape])
        query = self.norm2(query + self.dropout2(attended))
        feedforward = self.linear2(self.dropout3(F.relu(self.linear1(query))))
        return self.norm3(query + self.dropout4(feedforward))


class DeformableQueryFeatureDecoder(nn.Module):
    """用原图 patch 或已有特征图作为查询，输出与查询网格同分辨率的特征图。"""

    def __init__(
        self,
        ch: list[int],
        hidden_dim: int = 256,
        num_layers: int = 6,
        n_heads: int = 8,
        d_ffn: int = 1024,
        dropout: float = 0.0,
        n_points: int = 4,
        patch_size: int | None = 4,
    ):
        super().__init__()
        if len(ch) != 2:
            raise ValueError(f"查询特征解码器需要[查询输入, 记忆特征图]两路输入，实际得到{len(ch)}路。")
        if hidden_dim % n_heads or hidden_dim % 4:
            raise ValueError("查询特征维度必须同时能被注意力头数和4整除。")
        if num_layers < 1 or (patch_size is not None and (patch_size < 1 or 16 % patch_size)):
            raise ValueError("解码层数必须大于0。原图查询模式的 patch size 必须是16的正因数。")
        self.hidden_dim = hidden_dim
        self.patch_size = patch_size
        if patch_size is None:
            self.patch_embed = nn.Identity() if ch[0] == hidden_dim else nn.Conv2d(ch[0], hidden_dim, 1)
        else:
            self.patch_embed = nn.Conv2d(ch[0], hidden_dim, patch_size, stride=patch_size)
        self.memory_proj = nn.Sequential(
            nn.Conv2d(ch[1], hidden_dim, 1, bias=False), nn.BatchNorm2d(hidden_dim)
        )
        self.layers = nn.ModuleList(
            DeformableQueryFeatureDecoderLayer(hidden_dim, n_heads, d_ffn, dropout, n_points)
            for _ in range(num_layers)
        )
        self._query_geometry_cache = None

    def _apply(self, fn):
        """设备和精度迁移时丢弃非持久缓存，兼容旧版完整模型权重。"""
        self._query_geometry_cache = None
        return super()._apply(fn)

    def __getstate__(self):
        """运行时几何缓存不进入完整模型 checkpoint 或 EMA 深拷贝。"""
        state = super().__getstate__().copy()
        state.pop("_query_geometry_cache", None)
        return state

    def _query_geometry(self, h: int, w: int, like: torch.Tensor):
        """只缓存最近一个网格；缓存不进入 state_dict 或 EMA 参数列表。"""
        if torch.jit.is_tracing() or torch.onnx.is_in_onnx_export():
            reference = self._reference_points(h, w, like)
            return reference, self._position_embedding(reference, self.hidden_dim)
        key = (h, w, like.device, like.dtype, self.hidden_dim)
        cached = getattr(self, "_query_geometry_cache", None)
        if cached is None or cached[0] != key:
            with torch.inference_mode(False), torch.no_grad():
                reference = self._reference_points(h, w, like)
                position = self._position_embedding(reference, self.hidden_dim)
            cached = (key, reference, position)
            self._query_geometry_cache = cached
        return cached[1:]

    @staticmethod
    def _reference_points(h: int, w: int, like: torch.Tensor) -> torch.Tensor:
        """按 BCHW 展平顺序生成 (x, y) 归一化像素中心。"""
        y = (torch.arange(h, device=like.device, dtype=torch.float32) + 0.5) / h
        x = (torch.arange(w, device=like.device, dtype=torch.float32) + 0.5) / w
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij") if TORCH_1_11 else torch.meshgrid(y, x)
        return torch.stack((grid_x, grid_y), dim=-1).reshape(1, h * w, 1, 2).to(dtype=like.dtype)

    @staticmethod
    def _position_embedding(reference_points: torch.Tensor, hidden_dim: int) -> torch.Tensor:
        """根据查询网格生成与其展平顺序一致的二维正弦位置编码。"""
        coordinates = reference_points.squeeze(2).float() * (2.0 * math.pi)
        frequencies = torch.arange(hidden_dim // 4, device=coordinates.device, dtype=torch.float32)
        frequencies = 1.0 / (10000.0 ** (frequencies / (hidden_dim // 4)))
        x = coordinates[..., 0:1] * frequencies
        y = coordinates[..., 1:2] * frequencies
        return torch.cat((x.sin(), x.cos(), y.sin(), y.cos()), dim=-1).to(dtype=reference_points.dtype)

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        """按输入的查询网格解码，patch_size 为 None 时直接使用已有特征图。"""
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("查询特征解码器需要[查询输入, 记忆特征图]两路输入。")
        query_input, memory_input = x
        if self.patch_size is not None:
            height, width = query_input.shape[-2:]
            if height % 16 or width % 16:
                raise ValueError("原图高宽须为16的倍数，以便对齐DINOv3特征。")
            if memory_input.shape[-2:] != (height // 16, width // 16):
                raise ValueError("原图patch特征与DINOv3 stride=16特征尺寸未对齐。")
        query_map = self.patch_embed(query_input)
        memory_map = self.memory_proj(memory_input)
        batch, _, query_h, query_w = query_map.shape
        memory_h, memory_w = memory_map.shape[-2:]
        query = query_map.flatten(2).transpose(1, 2)
        memory = memory_map.flatten(2).transpose(1, 2)
        reference_points, query_pos = self._query_geometry(query_h, query_w, query)
        for layer in self.layers:
            query = layer(query, memory, [query_h, query_w], [memory_h, memory_w], reference_points, query_pos)
        return query.transpose(1, 2).reshape(batch, self.hidden_dim, query_h, query_w).contiguous()


class _DecoderSelfAttention(nn.MultiheadAttention):
    """在昇腾训练中将去噪掩码以布尔形式传给 SDPA。"""

    def forward(
        self, query, key, value, key_padding_mask=None, need_weights=True, attn_mask=None,
        average_attn_weights=True, is_causal=False,
    ):
        if (
            query.device.type == "npu"
            and self.training
            and self.batch_first
            and self._qkv_same_embed_dim
            and self.bias_k is None and self.bias_v is None and not self.add_zero_attn
            and self.dropout == 0
            and (query.dtype in (torch.float16, torch.bfloat16) or torch.is_autocast_enabled("npu"))
            and query is key
            and query.ndim == 3
            and value.shape == query.shape
            and attn_mask is not None
            and attn_mask.dtype == torch.bool
            and attn_mask.shape == (query.shape[1], query.shape[1])
            and key_padding_mask is None
            and not need_weights
            and not is_causal
            and not torch.are_deterministic_algorithms_enabled()
        ):
            batch, length, dim = query.shape
            # Q 和 K 来自同一输入，沿输出通道合并投影，保留 MHA 的参数及顺序。
            qk_weight, v_weight = self.in_proj_weight.split((2 * dim, dim))
            qk_bias, v_bias = self.in_proj_bias.split((2 * dim, dim)) if self.in_proj_bias is not None else (None, None)
            q, k = F.linear(query, qk_weight, qk_bias).reshape(batch, length, 2, self.num_heads, self.head_dim).unbind(2)
            v = F.linear(value, v_weight, v_bias).reshape(batch, length, self.num_heads, self.head_dim)
            # 二维布尔去噪掩码与融合算子都以 True 表示屏蔽。inner_precise=2 处理整行屏蔽。
            if (
                1 < length <= 2048
                and attn_mask.device == query.device
                and self.head_dim <= 256 and self.head_dim % 16 == 0
                and torch.backends.cuda.flash_sdp_enabled()
                and select_npu_attention_backend(q, k, v, num_heads=self.num_heads, input_layout="BSND") == "training"
            ):
                attended = torch.ops.npu.npu_fusion_attention_v3(
                    q, k, v, self.num_heads, "BSND",
                    atten_mask=attn_mask.contiguous(), scale=self.head_dim**-0.5, inner_precise=2,
                )[0]
            else:
                attended = F.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=~attn_mask
                ).transpose(1, 2)
            merged = attended.reshape(batch, length, dim)
            return F.linear(merged, self.out_proj.weight, self.out_proj.bias), None
        return super().forward(
            query, key, value, key_padding_mask, need_weights, attn_mask, average_attn_weights, is_causal
        )


class DeformableTransformerDecoderLayer(nn.Module):
    """Deformable Transformer Decoder Layer inspired by PaddleDetection and Deformable-DETR implementations.

    This class implements a single decoder layer with self-attention, cross-attention using multiscale deformable
    attention, and a feedforward network.

    Attributes:
        self_attn (nn.MultiheadAttention): Self-attention module.
        dropout1 (nn.Dropout): Dropout after self-attention.
        norm1 (nn.LayerNorm): Layer normalization after self-attention.
        cross_attn (MSDeformAttn): Cross-attention module.
        dropout2 (nn.Dropout): Dropout after cross-attention.
        norm2 (nn.LayerNorm): Layer normalization after cross-attention.
        linear1 (nn.Linear): First linear layer in the feedforward network.
        act (nn.Module): Activation function.
        dropout3 (nn.Dropout): Dropout in the feedforward network.
        linear2 (nn.Linear): Second linear layer in the feedforward network.
        dropout4 (nn.Dropout): Dropout after the feedforward network.
        norm3 (nn.LayerNorm): Layer normalization after the feedforward network.

    References:
        https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/transformers/deformable_transformer.py
        https://github.com/fundamentalvision/Deformable-DETR/blob/main/models/deformable_transformer.py
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        d_ffn: int = 1024,
        dropout: float = 0.0,
        act: nn.Module | None = None,
        n_levels: int = 4,
        n_points: int = 4,
    ):
        """Initialize the DeformableTransformerDecoderLayer with the given parameters.

        Args:
            d_model (int): Model dimension.
            n_heads (int): Number of attention heads.
            d_ffn (int): Dimension of the feedforward network.
            dropout (float): Dropout probability.
            act (nn.Module, optional): Activation function. Defaults to nn.ReLU() if None.
            n_levels (int): Number of feature levels.
            n_points (int): Number of sampling points per attention head per feature level.
        """
        super().__init__()

        # Self attention
        attention = _DecoderSelfAttention if IS_ASCEND and TORCH_2_4 else nn.MultiheadAttention
        self.self_attn = attention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # Cross attention
        self.cross_attn = MSDeformAttn(d_model, n_levels, n_heads, n_points)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

        # FFN
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.act = nn.ReLU() if act is None else act
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)

    @staticmethod
    def with_pos_embed(tensor: torch.Tensor, pos: torch.Tensor | None) -> torch.Tensor:
        """Add positional embeddings to the input tensor, if provided."""
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, tgt: torch.Tensor) -> torch.Tensor:
        """Perform forward pass through the Feed-Forward Network part of the layer.

        Args:
            tgt (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after FFN.
        """
        tgt2 = self.linear2(self.dropout3(self.act(self.linear1(tgt))))
        tgt = tgt + self.dropout4(tgt2)
        return self.norm3(tgt)

    def forward(
        self,
        embed: torch.Tensor,
        refer_bbox: torch.Tensor,
        feats: torch.Tensor,
        shapes: list,
        padding_mask: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        query_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Perform the forward pass through the entire decoder layer.

        Args:
            embed (torch.Tensor): Input embeddings with shape (bs, num_queries, d_model).
            refer_bbox (torch.Tensor): Normalized reference bounding boxes with shape (bs, num_queries, 4).
            feats (torch.Tensor): Flattened multi-level feature maps with shape (bs, sum(H_i * W_i), d_model).
            shapes (list): Feature shapes [(H_0, W_0), ..., (H_{L-1}, W_{L-1})].
            padding_mask (torch.Tensor, optional): Padding mask.
            attn_mask (torch.Tensor, optional): Attention mask.
            query_pos (torch.Tensor, optional): Query position embeddings.

        Returns:
            (torch.Tensor): Output tensor after decoder layer.
        """
        # Self attention
        q = k = self.with_pos_embed(embed, query_pos)
        tgt = self.self_attn(q, k, embed, attn_mask=attn_mask, need_weights=False)[0]
        embed = embed + self.dropout1(tgt)
        embed = self.norm1(embed)

        # Cross attention
        tgt = self.cross_attn(
            self.with_pos_embed(embed, query_pos), refer_bbox.unsqueeze(2), feats, shapes, padding_mask
        )
        embed = embed + self.dropout2(tgt)
        embed = self.norm2(embed)

        # FFN
        return self.forward_ffn(embed)


class DeformableTransformerDecoder(nn.Module):
    """Deformable Transformer Decoder based on PaddleDetection implementation.

    This class implements a complete deformable transformer decoder with multiple decoder layers and prediction heads
    for bounding box regression and classification.

    Attributes:
        layers (nn.ModuleList): List of decoder layers.
        num_layers (int): Number of decoder layers.
        hidden_dim (int): Hidden dimension.
        eval_idx (int): Index of the layer to use during evaluation.

    References:
        https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/transformers/deformable_transformer.py
    """

    def __init__(self, hidden_dim: int, decoder_layer: nn.Module, num_layers: int, eval_idx: int = -1):
        """Initialize the DeformableTransformerDecoder with the given parameters.

        Args:
            hidden_dim (int): Hidden dimension.
            decoder_layer (nn.Module): Decoder layer module.
            num_layers (int): Number of decoder layers.
            eval_idx (int): Index of the layer to use during evaluation.
        """
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.eval_idx = eval_idx if eval_idx >= 0 else num_layers + eval_idx

    def forward(
        self,
        embed: torch.Tensor,  # decoder embeddings
        refer_bbox: torch.Tensor,  # anchor
        feats: torch.Tensor,  # image features
        shapes: list,  # feature shapes
        bbox_head: nn.ModuleList,
        score_head: nn.ModuleList,
        pos_mlp: nn.Module,
        attn_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
    ):
        """Perform the forward pass through the entire decoder.

        Args:
            embed (torch.Tensor): Decoder embeddings with shape (bs, num_queries, hidden_dim).
            refer_bbox (torch.Tensor): Reference bounding boxes as unnormalized logits (sigmoid is applied internally).
            feats (torch.Tensor): Flattened multi-level image features with shape (bs, sum(H_i * W_i), hidden_dim).
            shapes (list): Feature shapes [(H_0, W_0), ..., (H_{L-1}, W_{L-1})].
            bbox_head (nn.ModuleList): Per-layer bounding box prediction heads.
            score_head (nn.ModuleList): Per-layer score prediction heads.
            pos_mlp (nn.Module): MLP generating query position embeddings from reference boxes.
            attn_mask (torch.Tensor, optional): Attention mask.
            padding_mask (torch.Tensor, optional): Padding mask.

        Returns:
            dec_bboxes (torch.Tensor): Decoded normalized bounding boxes with shape (L, bs, num_queries, 4), where L is
                num_layers in training and 1 (the `eval_idx` layer) in inference.
            dec_cls (torch.Tensor): Classification logits with shape (L, bs, num_queries, nc).
        """
        output = embed
        dec_bboxes = []
        dec_cls = []
        # Match inverse_sigmoid(sigmoid(x), eps=1e-5) behavior while avoiding repeated inverse_sigmoid calls.
        eps = 1e-5
        logit_min = math.log(eps / (1.0 - eps))
        logit_max = -logit_min
        refer_bbox_logits_det = refer_bbox.clamp(min=logit_min, max=logit_max)
        refer_bbox = refer_bbox_logits_det.sigmoid()
        refer_bbox_logits_for_loss = refer_bbox_logits_det
        for i, layer in enumerate(self.layers):
            output = layer(output, refer_bbox, feats, shapes, padding_mask, attn_mask, pos_mlp(refer_bbox))

            bbox = bbox_head[i](output)
            ref_logits = refer_bbox_logits_for_loss if (self.training and i > 0) else refer_bbox_logits_det
            refined_logits = bbox + ref_logits
            refined_bbox = refined_logits.sigmoid()

            if self.training:
                dec_cls.append(score_head[i](output))
                dec_bboxes.append(refined_bbox)
            elif i == self.eval_idx:
                dec_cls.append(score_head[i](output))
                dec_bboxes.append(refined_bbox)
                break

            refer_bbox_logits_for_loss = refined_logits.clamp(min=logit_min, max=logit_max)
            refer_bbox_logits_det = refer_bbox_logits_for_loss.detach() if self.training else refer_bbox_logits_for_loss
            refer_bbox = refer_bbox_logits_det.sigmoid()

        return torch.stack(dec_bboxes), torch.stack(dec_cls)


class RoPEViT(nn.Module):
    def __init__(
        self,
        c1: int,
        embed_dim: int,
        num_heads: int,
        num_layers: int,
        ffn_ratio: float = 4.0,
        rope_rescale_coords: float | None = None,
    ):
        super().__init__()
        self.c1, self.embed_dim, self.num_heads, self.num_layers = c1, embed_dim, num_heads, num_layers

        self.proj = nn.Linear(c1, embed_dim) if c1 != embed_dim else nn.Identity()
        self.rope_embed = RopePositionEmbedding(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dtype=torch.float32,
            rescale_coords=rope_rescale_coords,
        )
        self.blocks = nn.ModuleList(
            [
                SelfAttentionBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    ffn_ratio=ffn_ratio,
                    qkv_bias=True,
                    proj_bias=True,
                    ffn_bias=True,
                    init_values=1e-5,
                    mask_k_bias=True,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self._init_dinov3_style_weights()

    def _init_dinov3_style_weights(self):
        """Align initialization with DINOv3 ViT blocks (Linear/LayerNorm/LayerScale and masked K-bias)."""
        self.rope_embed._init_weights()
        for module in self.modules():
            if isinstance(module, nn.Linear):
                trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
                if hasattr(module, "bias_mask") and module.bias_mask is not None:
                    o = module.out_features
                    module.bias_mask.fill_(1)
                    module.bias_mask[o // 3 : 2 * o // 3].fill_(0)
            elif isinstance(module, nn.LayerNorm):
                module.reset_parameters()
            elif isinstance(module, LayerScale):
                module.reset_parameters()

    def prepare_tokens(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        if x.ndim != 4:
            raise ValueError(f"RoPEViT expects a BCHW tensor, but got shape {tuple(x.shape)}")
        _, _, h, w = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.proj(x)
        return x, (h, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, (h, w) = self.prepare_tokens(x)
        rope_sincos = self.rope_embed(H=h, W=w)
        for blk in self.blocks:
            x = blk(x, rope_sincos)
        x = self.norm(x)
        return x.transpose(1, 2).reshape(x.shape[0], self.embed_dim, h, w).contiguous()
