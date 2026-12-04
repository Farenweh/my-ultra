# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""DEIMv2 的 MAL、边界分布监督和定位自蒸馏。"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.ops import xywh2xyxy

from .loss import DETRLoss
from .ops import HungarianMatcher

if TYPE_CHECKING:
    from ultralytics.nn.modules.deimv2 import DEIMv2Output


class DEIMv2DetectionLoss(nn.Module):
    """对最终层、辅助层、编码器和去噪分支计算 DEIMv2 的监督。"""

    def __init__(self, reg_scale: float = 4.0, gamma: float = 1.5):
        """设置边界距离尺度和 MAL 的指数。"""
        super().__init__()
        self.reg_scale = reg_scale
        self.gamma = gamma
        self.matcher = HungarianMatcher(cost_gain={"class": 2, "bbox": 5, "giou": 2})

    @staticmethod
    def _union(matches):
        """汇总各层匹配，同一个 query 保留出现次数最多的 GT。"""
        merged = []
        for image_matches in zip(*matches):
            counts = Counter(
                (query, target)
                for queries, targets in image_matches
                for query, target in zip(queries.tolist(), targets.tolist())
            )
            by_query = {}
            for (query, target), _ in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0])):
                by_query.setdefault(query, target)
            queries = torch.tensor(list(by_query), dtype=torch.long)
            targets = torch.tensor(list(by_query.values()), dtype=torch.long)
            merged.append((queries, targets))
        return merged

    @staticmethod
    def _indices(matches, device):
        (batch, query), target = DETRLoss._get_index(matches)
        return (batch.to(device), query.to(device)), target.to(device)

    def _classification_and_boxes(self, boxes, scores, targets, classification, localization, norms):
        (cls_index, cls_target), (box_index, box_target) = classification, localization
        target_boxes = targets["bboxes"].float()
        scores = scores.float()
        cls_iou = bbox_iou(boxes[cls_index].detach().float(), target_boxes[cls_target], xywh=True).flatten()
        cls_iou = cls_iou.clamp(0, 1)
        cls_indices = (*cls_index, targets["cls"][cls_target])
        soft_target = torch.zeros_like(scores)
        soft_target[cls_indices] = cls_iou.pow(self.gamma)
        weights = scores.detach().sigmoid().pow(self.gamma)
        weights[cls_indices] = 1.0
        mal = F.binary_cross_entropy_with_logits(scores, soft_target, weights, reduction="sum") / norms[0]

        predicted = boxes[box_index].float()
        expected = target_boxes[box_target]
        l1 = F.l1_loss(predicted, expected, reduction="sum") * 5 / norms[1]
        giou = (1 - bbox_iou(predicted, expected, xywh=True, GIoU=True)).sum() * 2 / norms[1]
        return mal, l1, giou

    def _bin_targets(self, reference, gt_boxes, bins):
        center, size = reference.float().chunk(2, -1)
        size = size.clamp_min(1e-12)
        gt_corners = xywh2xyxy(gt_boxes.float())
        distances = torch.cat(((center - gt_corners[..., :2]) / size, (gt_corners[..., 2:] - center) / size), -1)
        offsets = self.reg_scale * (distances - 0.5)
        left = (offsets.unsqueeze(-1) >= bins).sum(-1).sub(1).clamp(0, bins.numel() - 2)
        right_weight = ((offsets - bins[left]) / (bins[left + 1] - bins[left])).clamp(0, 1)
        return left, right_weight

    def _local_losses(self, boxes, scores, corners, reference, targets, match, bins, normalizer, balance):
        index, gt_index = match
        gt = targets["bboxes"][gt_index].float()
        left, right_weight = self._bin_targets(reference[index].detach(), gt, bins)
        teacher = (corners[-1].detach().float().unflatten(-1, (4, bins.numel())) / 5).softmax(-1)
        confidence = scores[-1].detach().float().sigmoid().amax(-1)
        fgl, ddf = boxes.new_zeros(()), boxes.new_zeros(())
        positives = gt_index.numel()
        negatives = scores.shape[1] * scores.shape[2] - positives
        for i, (layer_boxes, layer_corners) in enumerate(zip(boxes, corners)):
            logits = layer_corners.float().unflatten(-1, (4, bins.numel()))
            iou = bbox_iou(layer_boxes[index].detach().float(), gt, xywh=True).clamp(0, 1)
            logp = logits[index].log_softmax(-1)
            lower = logp.gather(-1, left.unsqueeze(-1)).squeeze(-1)
            upper = logp.gather(-1, (left + 1).unsqueeze(-1)).squeeze(-1)
            fgl = fgl - (lower.lerp(upper, right_weight) * iou).sum()
            if i < len(corners) - 1:
                quality = confidence.clone()
                quality[index] = iou.flatten()
                divergence = F.kl_div((logits / 5).log_softmax(-1), teacher, reduction="none").sum(-1).mean(-1)
                # KL 理论上非负，截去 AMP 下相近分布产生的浮点舍入误差。
                per_query = 25 * quality * divergence.clamp_min(0)
                positive_sum = per_query[index].sum()
                negative_sum = (per_query.sum() - positive_sum).clamp_min(0)
                ddf = ddf + (
                    balance[0] * positive_sum / max(positives, 1) + balance[1] * negative_sum / max(negatives, 1)
                ) / max(sum(balance), 1)
        return fgl * 0.15 / normalizer, ddf * 1.5

    def forward(self, out: DEIMv2Output, targets: dict, bins: torch.Tensor, distributed: bool = False):
        """跨层定位使用匹配汇总，分类使用各层自身的匹配。"""
        dn_count = out.dn_meta["dn_num_split"][0] if out.dn_meta is not None else 0
        boxes, scores, corners = (x[:, :, dn_count:] for x in (out.boxes, out.scores, out.corners))
        coarse = (out.coarse_boxes[:, dn_count:], out.coarse_scores[:, dn_count:])
        encoder = (out.encoder_boxes, out.encoder_scores)
        regular = [*zip(boxes, scores), coarse, encoder]
        matches = [self.matcher(b, s, targets["bboxes"], targets["cls"], targets["gt_groups"]) for b, s in regular]
        union = self._union(matches)
        match_count = sum(len(query) for query, _ in union)
        norm = boxes.new_tensor([len(targets["cls"]), match_count], dtype=torch.float32)
        if distributed and dist.is_available() and dist.is_initialized():
            dist.all_reduce(norm)
            norm = norm / dist.get_world_size()
        class_norm, union_norm = norm.clamp_min(1).unbind()

        union_indices = self._indices(union, boxes.device)
        totals = [boxes.new_zeros(()) for _ in range(3)]
        for (layer_boxes, logits), layer_matches in zip(regular, matches):
            cls_indices = self._indices(layer_matches, boxes.device)
            losses = self._classification_and_boxes(
                layer_boxes, logits, targets, cls_indices, union_indices, (class_norm, union_norm)
            )
            totals = [before + after for before, after in zip(totals, losses)]

        # 蒸馏对正负 query 分开平均，组权重使用匹配 query 数量的平方根。
        balance = (match_count**0.5, (boxes.shape[1] * boxes.shape[2] - match_count) ** 0.5)
        bins = bins.float()
        fgl, ddf = self._local_losses(
            boxes, scores, corners, out.reference[:, dn_count:], targets, union_indices, bins, union_norm, balance
        )
        if dn_count:
            meta = out.dn_meta
            dn_matches = DETRLoss.get_dn_match_indices(
                meta["dn_pos_idx"], meta["dn_num_group"], meta["dn_gt_idx"]
            )
            dn_indices = self._indices(dn_matches, boxes.device)
            dn_norm = class_norm * meta["dn_num_group"]
            dn_boxes, dn_scores, dn_corners = (x[:, :, :dn_count] for x in (out.boxes, out.scores, out.corners))
            dn_coarse = (out.coarse_boxes[:, :dn_count], out.coarse_scores[:, :dn_count])
            for layer_boxes, logits in [*zip(dn_boxes, dn_scores), dn_coarse]:
                losses = self._classification_and_boxes(
                    layer_boxes, logits, targets, dn_indices, dn_indices, (dn_norm, dn_norm)
                )
                totals = [before + after for before, after in zip(totals, losses)]
            dn_fgl, dn_ddf = self._local_losses(
                dn_boxes,
                dn_scores,
                dn_corners,
                out.reference[:, :dn_count],
                targets,
                dn_indices,
                bins,
                dn_norm,
                balance,
            )
            fgl, ddf = fgl + dn_fgl, ddf + dn_ddf
        mal, l1, giou = totals
        return {"mal_loss": mal, "l1_loss": l1, "giou_loss": giou, "fgl_loss": fgl, "ddf_loss": ddf}
