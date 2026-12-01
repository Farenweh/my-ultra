from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from ultralytics.utils.attention import is_ascend_910b

from .attention import Attention
from .config import CRADIOv3Config
from .cpe import CPEPatchGenerator


class LayerScale(nn.Module):
    """使用官方safetensors中的grandma参数名。"""

    def __init__(self, dim: int, init_values: float, *, device=None, dtype=None):
        super().__init__()
        self.grandma = nn.Parameter(torch.full((dim,), init_values, device=device, dtype=dtype))

    def forward(self, x: Tensor) -> Tensor:
        return x * self.grandma


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, *, device=None, dtype=None):
        super().__init__()
        factory = {"device": device, "dtype": dtype}
        self.fc1 = nn.Linear(dim, hidden_dim, **factory)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim, **factory)

    @torch.jit.unused
    def _alignment_padding(self, x: Tensor) -> int:
        if not (
            x.ndim == 3
            and x.shape[0] >= 4
            and x.shape[1] >= 1536
            and is_ascend_910b(x)
            and type(self.fc1) is nn.Linear
            and type(self.fc2) is nn.Linear
            and type(self.act) is nn.GELU
            and self.fc1.weight.dtype == self.fc2.weight.dtype == torch.float32
            and torch.is_autocast_enabled("npu")
            and torch.get_autocast_dtype("npu") in (torch.float16, torch.bfloat16)
        ):
            return 0
        padding = -self.fc1.out_features % 256
        if padding > 64 or padding == 0:
            return 0
        if (self.fc1.in_features, self.fc1.out_features) == (1152, 4304):
            rows = x.shape[0] * x.shape[1]
            # 910B 的 4352 列分块在这段行数上可能改变第一层投影的累加顺序。
            # 前一段用实测可保留原结果的 4480 列，后一段沿用原投影。
            if 12800 < rows <= 13312:
                padding = 4480 - self.fc1.out_features
            elif 13312 < rows <= 16384:
                return 0
        hooks = nn.modules.module
        if (
            hooks._global_forward_hooks or hooks._global_forward_pre_hooks
            or hooks._global_backward_hooks or hooks._global_backward_pre_hooks
        ):
            return 0
        for module in (self.fc1, self.act, self.fc2):
            if module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks:
                return 0
        return padding

    def forward(self, x: Tensor) -> Tensor:
        # 仅在两次投影之间补零；持久权重、有效通道及其梯度仍使用 checkpoint 原有形状。
        padding = 0 if torch.jit.is_scripting() else self._alignment_padding(x)
        if padding:
            dtype = torch.get_autocast_dtype("npu")
            weight1 = F.pad(self.fc1.weight.to(dtype), (0, 0, 0, padding))
            bias1 = F.pad(self.fc1.bias.to(dtype), (0, padding)) if self.fc1.bias is not None else None
            weight2 = F.pad(self.fc2.weight.to(dtype), (0, padding))
            hidden = self.act(F.linear(x, weight1, bias1))
            return F.linear(hidden, weight2, self.fc2.bias)
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, config: CRADIOv3Config, *, device=None, dtype=None):
        super().__init__()
        factory = {"device": device, "dtype": dtype}
        self.norm1 = nn.LayerNorm(config.width, eps=1e-6, **factory)
        self.attn = Attention(config.width, config.heads, family=config.family, **factory)
        self.ls1 = (
            LayerScale(config.width, config.layer_scale, **factory) if config.layer_scale is not None else nn.Identity()
        )
        self.norm2 = nn.LayerNorm(config.width, eps=1e-6, **factory)
        self.mlp = Mlp(config.width, config.effective_mlp_hidden_dim, **factory)
        self.ls2 = (
            LayerScale(config.width, config.layer_scale, **factory) if config.layer_scale is not None else nn.Identity()
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class VisionTransformer(nn.Module):
    """C-RADIOv3/v4共享的纯视觉编码器。"""

    def __init__(
        self,
        config: CRADIOv3Config,
        *,
        initialize: bool = True,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.config = config
        self.embed_dim = config.width
        self.patch_size = config.patch_size
        self.grad_checkpointing = False
        self.frozen_deterministic = False
        self.patch_generator = CPEPatchGenerator(
            config.width,
            patch_size=config.patch_size,
            max_resolution=config.max_resolution,
            prefix_tokens=config.prefix_tokens,
            device=device,
            dtype=dtype,
        )
        if config.base_registers:
            self.reg_token = nn.Parameter(
                torch.empty(1, config.base_registers, config.width, device=device, dtype=dtype)
            )
        self.blocks = nn.ModuleList(Block(config, device=device, dtype=dtype) for _ in range(config.depth))
        self.norm = nn.Identity()
        if initialize:
            self.reset_parameters(norm_layer)

    def reset_parameters(self, norm_layer: Callable[..., nn.Module] = nn.LayerNorm) -> None:
        del norm_layer
        self.patch_generator.reset_parameters()
        if hasattr(self, "reg_token"):
            nn.init.normal_(self.reg_token, std=self.config.width**-0.5)
        for module in self.modules():
            if isinstance(module, nn.Linear) and module is not self.patch_generator.embedder:
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def set_grad_checkpointing(self, enable: bool = True) -> None:
        self.grad_checkpointing = enable

    def forward_features(self, x: Tensor) -> Tensor:
        stochastic = self.training and not self.frozen_deterministic
        x = self.patch_generator(x, stochastic=stochastic)
        for block in self.blocks:
            if self.grad_checkpointing and not torch.jit.is_scripting():
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return self.norm(x)

    def forward(self, x: Tensor) -> Tensor:
        return self.forward_features(x)
