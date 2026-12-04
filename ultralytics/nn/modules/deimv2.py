# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""DEIMv2 的分布式边框回归检测头（https://arxiv.org/abs/2509.20787）。"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from ultralytics.utils.npu import rms_norm_with_npu_fallback, swiglu_with_npu_fallback

from .head import RTDETRDecoder
from .transformer import MLP, _DecoderSelfAttention
from .utils import bias_init_with_prob, inverse_sigmoid, multi_scale_deformable_attn_pytorch


class DEIMv2Output(NamedTuple):
    """损失所需的各层框、类别、边界分布和辅助输出。"""

    boxes: torch.Tensor
    scores: torch.Tensor
    corners: torch.Tensor
    reference: torch.Tensor
    coarse_boxes: torch.Tensor
    coarse_scores: torch.Tensor
    encoder_boxes: torch.Tensor
    encoder_scores: torch.Tensor
    dn_meta: dict | None


class _RMSNorm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm_with_npu_fallback(x, self.weight, 1e-6)


class _DEIMv2CrossAttention(nn.Module):
    """各尺度独立设置采样点数，所有真实采样点共同做 softmax。"""

    def __init__(self, width: int, heads: int, points: tuple[int, ...]):
        super().__init__()
        self.heads = heads
        self.points = points
        self.total_points = sum(points)
        self.max_points = max(points)
        self.offsets = nn.Linear(width, heads * self.total_points * 2)
        self.weights = nn.Linear(width, heads * self.total_points)

        phase = torch.arange(heads, dtype=torch.float32) * (2 * math.pi / heads)
        direction = torch.stack((phase.cos(), phase.sin()), dim=-1)
        direction = direction / direction.abs().amax(dim=-1, keepdim=True)
        radii = torch.cat([torch.arange(1, count + 1, dtype=torch.float32) for count in points])
        nn.init.zeros_(self.offsets.weight)
        nn.init.zeros_(self.weights.weight)
        nn.init.zeros_(self.weights.bias)
        with torch.no_grad():
            self.offsets.bias.copy_((direction[:, None, :] * radii[None, :, None]).flatten())
        scales = [0.5 / count for count in points for _ in range(count)]
        self.register_buffer("offset_scale", torch.tensor(scales).unsqueeze(-1), persistent=False)

    def forward(self, query, reference, value, shapes):
        batch, count, _ = query.shape
        offsets = self.offsets(query).reshape(batch, count, self.heads, self.total_points, 2)
        weights = self.weights(query).reshape(batch, count, self.heads, self.total_points).softmax(-1)
        reference = reference[:, :, None, None].to(offsets.dtype)
        locations = reference[..., :2] + offsets * self.offset_scale.to(offsets.dtype) * reference[..., 2:]
        if self.total_points != self.max_points * len(self.points):
            # 共用 MSDA 内核要求各尺度点数相同，用零权重补齐。
            padding = [self.max_points - count for count in self.points]
            locations = torch.cat(
                [F.pad(part, (0, 0, 0, pad)) for part, pad in zip(locations.split(self.points, -2), padding)], dim=-2
            )
            weights = torch.cat(
                [F.pad(part, (0, pad)) for part, pad in zip(weights.split(self.points, -1), padding)], dim=-1
            )
        return multi_scale_deformable_attn_pytorch(value, shapes, locations, weights)


class _DEIMv2DecoderLayer(nn.Module):
    def __init__(self, width, heads, points, ffn, dropout, gateway):
        super().__init__()
        self.self_attn = _DecoderSelfAttention(width, heads, dropout=dropout, batch_first=True)
        self.cross_attn = _DEIMv2CrossAttention(width, heads, points)
        self.ffn_in = nn.Linear(width, ffn)
        self.ffn_out = nn.Linear(ffn // 2, width)
        nn.init.xavier_uniform_(self.ffn_in.weight)
        nn.init.xavier_uniform_(self.ffn_out.weight)
        nn.init.zeros_(self.ffn_in.bias)
        nn.init.zeros_(self.ffn_out.bias)
        self.norm1, self.norm2, self.norm3 = (_RMSNorm(width) for _ in range(3))
        self.dropout = nn.Dropout(dropout)
        self.gate = nn.Linear(2 * width, 2 * width) if gateway else None
        if self.gate is not None:
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    def forward(self, x, pos, reference, value, shapes, mask):
        query = x + pos
        attended = self.self_attn(query, query, x, attn_mask=mask, need_weights=False)[0]
        x = self.norm1(x + self.dropout(attended))
        cross = self.dropout(self.cross_attn(x + pos, reference, value, shapes))
        if self.gate is None:
            x = self.norm2(x + cross)
        else:
            residual_gate, cross_gate = self.gate(torch.cat((x, cross), dim=-1)).sigmoid().chunk(2, -1)
            x = self.norm2(residual_gate * x + cross_gate * cross)
        ffn = self.ffn_out(swiglu_with_npu_fallback(self.ffn_in(x), dim=-1))
        return self.norm3((x + self.dropout(ffn)).clamp(-65504, 65504))


class DEIMv2Decoder(RTDETRDecoder):
    """复用 RT-DETR 的候选框和推理接口，使用 DEIMv2 的分布式边框细化。"""

    def __init__(
        self,
        nc: int,
        ch: list[int] | tuple[int, ...],
        hd: int = 256,
        nq: int = 300,
        ndp: int | list[int] | tuple[int, ...] | None = None,
        nh: int = 8,
        ndl: int = 6,
        d_ffn: int = 2048,
        dropout: float = 0.0,
        eval_idx: int = -1,
        nd: int = 100,
        reg_max: int = 32,
        reg_scale: float = 4.0,
        use_gateway: bool = True,
    ):
        """设置采样点、解码层和每条边的分布区间。"""
        if ndp is None:
            points = (3, 6, 3) if len(ch) == 3 else (4,) * len(ch)
        else:
            points = (ndp,) * len(ch) if isinstance(ndp, int) else tuple(ndp)
        eval_idx = ndl + eval_idx if eval_idx < 0 else eval_idx
        if not (0 <= eval_idx < ndl and nq > 0 and nh > 0 and hd > 0 and hd % nh == 0):
            raise ValueError("DEIMv2 的解码层、查询数、注意力头数或隐藏维度无效。")
        if not ch or len(points) != len(ch) or min(points) < 1 or d_ffn < 2 or d_ffn % 2:
            raise ValueError("DEIMv2 需要为每个尺度指定正采样点数，且 FFN 宽度必须为正偶数。")
        if reg_max < 4 or reg_max % 2 or not math.isfinite(reg_scale) or reg_scale <= 0:
            raise ValueError("reg_max 应为至少为 4 的偶数，reg_scale 应为有限正数。")
        super().__init__(nc, ch, hd, nq, max(points), nh, ndl, d_ffn, dropout, nd=nd)
        self.reg_max = reg_max
        self.reg_scale = reg_scale
        self.eval_idx = eval_idx
        self.decoder = nn.ModuleList(
            _DEIMv2DecoderLayer(hd, nh, points, d_ffn, dropout, use_gateway) for _ in range(ndl)
        )
        self.query_pos_head = MLP(4, hd, hd, 3, act=nn.SiLU)
        self.pre_bbox_head = MLP(hd, hd, 4, 3, act=nn.SiLU)
        self.dec_bbox_head = nn.ModuleList(MLP(hd, hd, 4 * (reg_max + 1), 3, act=nn.SiLU) for _ in range(ndl))
        self.quality_head = nn.ModuleList(MLP(20, 64, 1, 2, act=nn.SiLU) for _ in range(ndl))
        for mlp in [self.pre_bbox_head, *self.dec_bbox_head, *self.quality_head]:
            nn.init.zeros_(mlp.layers[-1].weight)
            nn.init.zeros_(mlp.layers[-1].bias)
        for cls in [self.enc_score_head, *self.dec_score_head]:
            nn.init.constant_(cls.bias, bias_init_with_prob(0.01))

        # 将 bins 向中心加密。reg_scale 同时控制区间端点和框距离的相对尺度。
        inner = (1 + 0.5 * reg_scale) ** (torch.arange(1, reg_max // 2, dtype=torch.float32) / (reg_max // 2 - 1)) - 1
        bins = torch.cat((torch.tensor([-reg_scale]), -inner.flip(0), torch.zeros(1), inner, torch.tensor([reg_scale])))
        self.register_buffer("box_bins", bins)

    def _decode_boxes(self, probs, reference):
        offsets = (probs * self.box_bins.float()).sum(-1)
        center, size = reference.chunk(2, dim=-1)
        sides = size.repeat(1, 1, 2) * (0.5 + offsets / self.reg_scale)
        left_top = center - sides[..., :2]
        right_bottom = center + sides[..., 2:]
        return torch.cat(((left_top + right_bottom) * 0.5, right_bottom - left_top), dim=-1)

    def forward(self, x: list[torch.Tensor], batch: dict | None = None, *, full_loss: bool = False):
        """按需保留完整监督输出，并用评估层的普通查询生成预测。"""
        from ultralytics.models.utils.ops import get_cdn_group

        collect_all_layers = self.training or full_loss
        feats, shapes = self._get_encoder_input(x)
        dn_embed, dn_bbox, attn_mask, dn_meta = get_cdn_group(
            batch,
            self.nc,
            min(self.num_queries, feats.shape[1]),
            self.denoising_class_embed.weight,
            self.num_denoising,
            self.label_noise_ratio,
            self.box_noise_scale,
            collect_all_layers,
        )
        query, anchor_logits, enc_boxes, enc_scores = self._get_decoder_input(feats, shapes, dn_embed, dn_bbox)
        value = feats.unflatten(-1, (self.nhead, self.hidden_dim // self.nhead))
        anchor = anchor_logits.sigmoid()
        position = self.query_pos_head(anchor).clamp(-10, 10)
        layers_boxes, layers_scores, layers_corners = [], [], []
        reference = anchor
        previous_query = corners = 0

        for i, layer in enumerate(self.decoder):
            query = layer(query, position, reference, value, shapes, attn_mask)
            if i == 0:
                coarse_boxes = (self.pre_bbox_head(query).float() + inverse_sigmoid(anchor_logits.float().sigmoid())).sigmoid()
                coarse_scores = self.dec_score_head[0](query)
                initial_box = coarse_boxes.detach()

            corners = corners + self.dec_bbox_head[i](query + previous_query)
            probs = corners.unflatten(-1, (4, self.box_bins.numel())).float().softmax(-1)
            boxes = self._decode_boxes(probs, initial_box)
            if collect_all_layers or i == self.eval_idx:
                top = probs.topk(4, dim=-1).values
                stats = torch.cat((top, top.mean(-1, keepdim=True)), dim=-1).flatten(-2)
                scores = self.dec_score_head[i](query) + self.quality_head[i](stats.to(query.dtype))
                layers_boxes.append(boxes)
                layers_scores.append(scores)
                layers_corners.append(corners)
                if not collect_all_layers:
                    break
            reference = boxes.detach()
            previous_query = query.detach()

        if self.training and dn_meta is None:
            # 全空 batch 时保留去噪词嵌入的零梯度，保持 DDP 参数集合一致。
            layers_boxes[-1] = layers_boxes[-1] + self.denoising_class_embed.weight.sum() * 0
        output = DEIMv2Output(
            torch.stack(layers_boxes),
            torch.stack(layers_scores),
            torch.stack(layers_corners),
            initial_box,
            coarse_boxes,
            coarse_scores,
            enc_boxes,
            enc_scores,
            dn_meta,
        )
        if self.training:
            return output
        level = self.eval_idx if collect_all_layers else 0
        dn_count = dn_meta["dn_num_split"][0] if dn_meta is not None else 0
        predictions = self.postprocess(output.boxes[level, :, dn_count:], output.scores[level, :, dn_count:].sigmoid())
        return predictions if self.export else (predictions, output)
