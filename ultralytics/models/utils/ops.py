# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.ops import linear_sum_assignment, xywh2xyxy, xyxy2xywh
from ultralytics.utils.torch_utils import TORCH_2_4


class HungarianMatcher(nn.Module):
    """A module implementing the HungarianMatcher for optimal assignment between predictions and ground truth.

    HungarianMatcher performs optimal bipartite assignment over predicted and ground truth bounding boxes using a cost
    function that considers classification scores and bounding box coordinates. This is used in end-to-end object
    detection models like DETR.

    Attributes:
        cost_gain (dict[str, float]): Dictionary of cost coefficients for 'class', 'bbox', and 'giou' components.
        use_fl (bool): Whether to use Focal Loss for classification cost calculation.
        alpha (float): Alpha factor in Focal Loss calculation.
        gamma (float): Gamma factor in Focal Loss calculation.

    Methods:
        forward: Compute optimal assignment between predictions and ground truths for a batch.

    Examples:
        Initialize a HungarianMatcher with custom cost gains
        >>> matcher = HungarianMatcher(cost_gain={"class": 2, "bbox": 5, "giou": 2})

        Perform matching between predictions and ground truth
        >>> pred_boxes = torch.rand(2, 100, 4)  # batch_size=2, num_queries=100
        >>> pred_scores = torch.rand(2, 100, 80)  # 80 classes
        >>> gt_boxes = torch.rand(10, 4)  # 10 ground truth boxes
        >>> gt_classes = torch.randint(0, 80, (10,))
        >>> gt_groups = [5, 5]  # 5 GT boxes per image
        >>> indices = matcher(pred_boxes, pred_scores, gt_boxes, gt_classes, gt_groups)
    """

    def __init__(
        self,
        cost_gain: dict[str, float] | None = None,
        use_fl: bool = True,
        alpha: float = 0.25,
        gamma: float = 2.0,
    ):
        """Initialize HungarianMatcher for optimal assignment of predicted and ground truth bounding boxes.

        Args:
            cost_gain (dict[str, float], optional): Dictionary of cost coefficients for different matching cost
                components. Should contain keys 'class', 'bbox', and 'giou'.
            use_fl (bool): Whether to use Focal Loss for classification cost calculation.
            alpha (float): Alpha factor in Focal Loss calculation.
            gamma (float): Gamma factor in Focal Loss calculation.
        """
        super().__init__()
        if cost_gain is None:
            cost_gain = {"class": 1, "bbox": 5, "giou": 2}
        self.cost_gain = cost_gain
        self.use_fl = use_fl
        self.alpha = alpha
        self.gamma = gamma

    @staticmethod
    def _cost_to_cpu(cost: torch.Tensor) -> torch.Tensor:
        """同步回传匹配代价，供 CPU 求解器立即读取。"""
        if cost.device.type == "npu":
            # 锁页内存可由 TorchNPU 的主机分配器复用，避免并发 D2H 时临时准备普通内存页。
            # 临时修复，跟踪 https://gitcode.com/cann/driver/issues/256
            # 修复版驱动部署后，在 910B2 八卡、每卡 batch=24 下复测 C.cpu() 的回传长尾和训练吞吐。
            # 若普通回传的长尾消失且训练吞吐与锁页路径相当，可移除此提交并恢复 C.cpu()。
            return torch.empty_like(cost, device="cpu", pin_memory=True).copy_(cost)
        return cost.cpu()

    def _launch_match(self, boxes, scores, targets, labels, groups):
        from .npu_matching import start_assignment

        return start_assignment(self, boxes, scores, targets, labels, groups)

    def forward(
        self,
        pred_bboxes: torch.Tensor,
        pred_scores: torch.Tensor,
        gt_bboxes: torch.Tensor,
        gt_cls: torch.Tensor,
        gt_groups: list[int],
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Compute optimal assignment between predictions and ground truth using Hungarian algorithm.

        This method calculates matching costs based on classification scores and bounding box coordinates, then finds
        the optimal bipartite assignment between predictions and ground truth.

        Args:
            pred_bboxes (torch.Tensor): Predicted bounding boxes with shape (batch_size, num_queries, 4).
            pred_scores (torch.Tensor): Predicted classification scores with shape (batch_size, num_queries,
                num_classes).
            gt_bboxes (torch.Tensor): Ground truth bounding boxes with shape (num_gts, 4).
            gt_cls (torch.Tensor): Ground truth class labels with shape (num_gts,).
            gt_groups (list[int]): Number of ground truth boxes for each image in the batch.

        Returns:
            (list[tuple[torch.Tensor, torch.Tensor]]): A list of size batch_size, each element is a tuple (index_i,
                index_j), where index_i is the tensor of indices of the selected predictions (in order) and index_j is
                the tensor of indices of the corresponding selected ground truth targets (in order), offset into the
                concatenated `gt_bboxes`. For each batch element, len(index_i) = len(index_j) =
                min(num_queries, num_target_boxes).
        """
        bs, nq, _ = pred_scores.shape

        if sum(gt_groups) == 0:
            return [(torch.tensor([], dtype=torch.long), torch.tensor([], dtype=torch.long)) for _ in range(bs)]

        if pred_bboxes.device.type == "npu":
            pending = self._launch_match(pred_bboxes[None], pred_scores[None], gt_bboxes, gt_cls, gt_groups)
            if pending is not None:
                return pending.solve(packed=False)[0]

        gt_offsets_np = np.zeros(bs, dtype=np.int64)
        if bs > 1:
            gt_offsets_np[1:] = np.cumsum(gt_groups[:-1], dtype=np.int64)
        # 无效填充列不进入匹配，使用一次索引构造避免逐图设备写入。
        pad_indices_np = gt_offsets_np[:, None] + np.arange(max(gt_groups), dtype=np.int64)[None, :]
        np.minimum(pad_indices_np, len(gt_bboxes) - 1, out=pad_indices_np)
        pad_indices = torch.from_numpy(pad_indices_np).to(gt_bboxes.device)
        gt_bboxes = gt_bboxes[pad_indices]
        gt_cls = gt_cls[pad_indices]
        pred_scores = pred_scores.detach().float()  # 保留上游 FP32 代价计算，避免 AMP 概率饱和。
        pred_scores = pred_scores.sigmoid() if self.use_fl else F.softmax(pred_scores, dim=-1)
        pred_bboxes = pred_bboxes.detach().float()

        # Compute classification cost
        pred_scores = pred_scores.gather(2, gt_cls[:, None].expand(-1, nq, -1))
        if self.use_fl:
            neg_cost_class = (1 - self.alpha) * (pred_scores**self.gamma) * (-(1 - pred_scores + 1e-8).log())
            pos_cost_class = self.alpha * ((1 - pred_scores) ** self.gamma) * (-(pred_scores + 1e-8).log())
            cost_class = pos_cost_class - neg_cost_class
        else:
            cost_class = -pred_scores

        # Compute L1 cost between boxes
        cost_bbox = (pred_bboxes.unsqueeze(2) - gt_bboxes.unsqueeze(1)).abs().sum(-1)

        # Compute GIoU cost between boxes within each image
        cost_giou = 1.0 - bbox_iou(pred_bboxes.unsqueeze(2), gt_bboxes.unsqueeze(1), xywh=True, GIoU=True).squeeze(-1)

        # Combine costs into final cost matrix
        C = (
            self.cost_gain["class"] * cost_class
            + self.cost_gain["bbox"] * cost_bbox
            + self.cost_gain["giou"] * cost_giou
        )

        # Set invalid values (NaNs and infinities) to 0
        C = torch.nan_to_num(C, nan=0.0, posinf=0.0, neginf=0.0)

        # 代价矩阵复用上游逐图计算，仅合并 CPU 匹配索引的张量构造。
        C_np = self._cost_to_cpu(C).numpy()
        indices = [linear_sum_assignment(c[:, :n]) for c, n in zip(C_np, gt_groups)]
        match_lengths = [len(src_idx) for src_idx, _ in indices]
        total_matches = sum(match_lengths)
        if total_matches == 0:
            return [(torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long)) for _ in range(bs)]

        src_np = np.concatenate([src_idx.astype(np.int64, copy=False) for src_idx, _ in indices], axis=0)
        dst_np = np.concatenate(
            [(dst_idx.astype(np.int64, copy=False) + gt_offsets_np[bi]) for bi, (_, dst_idx) in enumerate(indices)],
            axis=0,
        )
        src_all = torch.from_numpy(src_np)
        dst_all = torch.from_numpy(dst_np)
        src_split = src_all.split(match_lengths)
        dst_split = dst_all.split(match_lengths)
        return list(zip(src_split, dst_split))


def _make_denoising_mask(size, width, groups, device):
    group = torch.arange(size, device=device) // (2 * width)
    return (group[None, :] < groups) & (group[:, None] != group[None, :])


@lru_cache(maxsize=8)
def _cached_denoising_mask(size, width, groups, device, pid):
    mask = _make_denoising_mask(size, width, groups, device)
    stream = torch.npu.current_stream(device)
    ready = torch.npu.Event()
    ready.record(stream)
    return mask, stream, ready


def _denoising_mask(size, width, groups, device):
    # 每个进程最多保留八张各不超过 4 MiB 的掩码。跨流读取等待首次写入。
    if (
        device.type != "npu"
        or size * size > 4 * 1024 * 1024
        or not TORCH_2_4
        or torch.compiler.is_compiling()
        or getattr(torch.npu, "is_current_stream_capturing", lambda: True)()
    ):
        return _make_denoising_mask(size, width, groups, device)
    mask, producer, ready = _cached_denoising_mask(size, width, groups, device, os.getpid())
    stream = torch.npu.current_stream(device)
    if stream != producer:
        ready.wait(stream)
        mask.record_stream(stream)
    # 返回独立张量，调用方可原地修改，不会改变随后批次的掩码。
    return mask.clone()


def _denoising_boxes(targets: torch.Tensor, groups: int, scale: float) -> torch.Tensor:
    """共享各组的目标几何，保留正负样本的随机数次序和低精度舍入。"""
    repeats = 2 * groups
    total = len(targets)
    if targets.requires_grad:
        # 可微目标沿用逐副本的计算图，保留原有反向归约次序。
        boxes = targets.repeat(repeats, 1)
        corners = xywh2xyxy(boxes)
        half_wh = boxes[:, 2:] * (0.5 * scale)
        radius = torch.cat((half_wh, half_wh), dim=-1)
        sign = torch.randint_like(boxes, 0, 2) * 2.0 - 1.0
        part = torch.rand_like(boxes)
        negative = torch.arange(len(boxes), device=boxes.device) % (2 * total) >= total
        part = part + negative.to(part.dtype)[:, None]
        part *= sign
        corners += part * radius
        return torch.logit(xyxy2xywh(corners.clamp_(0, 1)), eps=1e-6)

    template = targets.new_empty((repeats * total, 4))
    bits = torch.randint_like(template, 0, 2)
    part = torch.rand_like(template)
    if targets.device.type == "npu":
        from .npu_matching import fused_denoising_boxes

        result = fused_denoising_boxes(targets, bits, part, scale)
        if result is not None:
            return result
    center, half = targets[:, :2], targets[:, 2:] / 2
    corners = torch.cat((center - half, center + half), dim=-1)
    half_wh = targets[:, 2:] * (0.5 * scale)
    radius = torch.cat((half_wh, half_wh), dim=-1)
    part.view(groups, 2, total, 4)[:, 1].add_(1)
    perturbation = (part * (bits * 2.0 - 1.0)).view(repeats, total, 4) * radius
    noisy = (corners + perturbation).clamp_(0, 1)
    lo, hi = noisy[..., :2], noisy[..., 2:]
    return torch.logit(torch.cat(((lo + hi) / 2, hi - lo), dim=-1), eps=1e-6).reshape(-1, 4)


def get_cdn_group(
    batch: dict[str, Any] | None,
    num_classes: int,
    num_queries: int,
    class_embed: torch.Tensor,
    num_dn: int = 100,
    cls_noise_ratio: float = 0.5,
    box_noise_scale: float = 1.0,
    training: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, dict[str, Any] | None]:
    """Generate contrastive denoising training group with positive and negative samples from ground truths.

    This function creates denoising queries for contrastive denoising training by adding noise to ground truth bounding
    boxes and class labels. It generates both positive and negative samples to improve model robustness.

    Args:
        batch (dict[str, Any] | None): Batch dictionary containing 'cls' (torch.Tensor with shape (num_gts,)), 'bboxes'
            (torch.Tensor with shape (num_gts, 4)), 'batch_idx' (torch.Tensor), and 'gt_groups' (list[int]) indicating
            number of ground truths per image. None disables denoising.
        num_classes (int): Total number of object classes.
        num_queries (int): Number of object queries.
        class_embed (torch.Tensor): Class embedding weights to map labels to embedding space.
        num_dn (int): Number of denoising queries to generate.
        cls_noise_ratio (float): Noise ratio for class labels.
        box_noise_scale (float): Noise scale for bounding box coordinates.
        training (bool): Whether model is in training mode.

    Returns:
        padding_cls (torch.Tensor | None): Modified class embeddings for denoising with shape (bs, num_dn, embed_dim).
        padding_bbox (torch.Tensor | None): Modified bounding boxes for denoising with shape (bs, num_dn, 4).
        attn_mask (torch.Tensor | None): Attention mask for denoising with shape (tgt_size, tgt_size).
        dn_meta (dict[str, Any] | None): Meta information dictionary with 'dn_pos_idx', 'dn_gt_idx', 'dn_num_group', and
            'dn_num_split' keys.

    Examples:
        Generate denoising group for training
        >>> batch = {
        ...     "cls": torch.tensor([0, 1, 2]),
        ...     "bboxes": torch.rand(3, 4),
        ...     "batch_idx": torch.tensor([0, 0, 1]),
        ...     "gt_groups": [2, 1],
        ... }
        >>> class_embed = torch.rand(80, 256)  # 80 classes, 256 embedding dim
        >>> cdn_outputs = get_cdn_group(batch, 80, 100, class_embed, training=True)
    """
    if (not training) or num_dn <= 0 or batch is None:
        return None, None, None, None
    gt_groups = batch["gt_groups"]
    largest_group = max(gt_groups, default=0)
    max_nums = min(largest_group, num_dn)
    if max_nums == 0:
        return None, None, None, None

    packed = batch.get("_packed_dn_indices", False) and batch["bboxes"].device.type == "npu"

    num_group = num_dn // max_nums  # always >= 1, because max_nums is capped at num_dn
    # Pad gt to max_num of a batch
    bs = len(gt_groups)
    gt_cls = batch["cls"]  # (bs*num, )
    gt_bbox = batch["bboxes"]  # bs*num, 4
    b_idx = batch["batch_idx"]

    # Denoise a random subset of any image carrying more than num_dn boxes. Uncapped, num_group collapses to 1
    # and a 700-box image emits 1400 denoising queries against the 2 * num_dn budget, growing decoder self-attention
    # quadratically. The subset is redrawn on every call, so all boxes are still denoised across training.
    cap_ready = None
    if largest_group > max_nums:
        starts = np.cumsum([0, *gt_groups])
        kept = [min(n, max_nums) for n in gt_groups]
        ends = np.cumsum([0, *kept])
        chosen = np.concatenate([np.arange(start, start + count, dtype=np.int64) for start, count in zip(starts, kept)])
        host_index = torch.from_numpy(chosen)
        if gt_bbox.device.type == "npu":
            host_index = host_index.pin_memory()
        gt_idx = host_index.to(gt_bbox.device, non_blocking=True)
        for image, n in enumerate(gt_groups):
            # 原路径为每幅图采样一次，保留后续去噪和训练的随机数序列。
            perm = torch.randperm(n, device=gt_bbox.device)
            if n > max_nums:
                chosen = perm[:max_nums].sort().values + int(starts[image])
                gt_idx[int(ends[image]) : int(ends[image + 1])].copy_(chosen)
        gt_cls, gt_bbox, b_idx = gt_cls[gt_idx], gt_bbox[gt_idx], b_idx[gt_idx]
        gt_groups = kept
        if gt_idx.device.type == "npu" and not packed:
            copied = torch.empty_like(gt_idx, device="cpu", pin_memory=True)
            copied.copy_(gt_idx, non_blocking=True)
            cap_ready = torch.npu.Event()
            cap_ready.record(torch.npu.current_stream(gt_idx.device))
            gt_idx = copied
        elif not packed:
            gt_idx = gt_idx.cpu()
    else:
        gt_idx = None if packed else torch.arange(sum(gt_groups), dtype=torch.long, device="cpu")
    total_num = sum(gt_groups)

    repeats = 2 * num_group
    dn_cls = gt_cls.repeat(repeats)
    if cls_noise_ratio > 0:
        mask = torch.rand(dn_cls.shape, device=dn_cls.device) < cls_noise_ratio * 0.5
        new_label = torch.randint(0, num_classes, dn_cls.shape, dtype=dn_cls.dtype, device=dn_cls.device)
        dn_cls = torch.where(mask, new_label, dn_cls)

    dn_bbox = (
        _denoising_boxes(gt_bbox, num_group, box_noise_scale)
        if box_noise_scale > 0
        else gt_bbox.repeat(repeats, 1)
    )

    num_dn = max_nums * repeats
    sizes = np.asarray(gt_groups, dtype=np.int64)
    starts = np.cumsum(sizes) - sizes
    local = np.arange(total_num, dtype=np.int64) - np.repeat(starts, sizes)
    rows = np.arange(repeats, dtype=np.int64)[:, None] * max_nums + local
    local_slots = torch.from_numpy(rows)
    if gt_bbox.device.type == "npu":
        local_slots = local_slots.pin_memory()
    local_slots = local_slots.to(gt_bbox.device, non_blocking=True)
    slots = (b_idx.reshape(1, -1) * num_dn + local_slots).reshape(-1)
    values = class_embed[dn_cls]
    padding_cls = values.new_zeros(bs * num_dn, values.shape[-1])
    padding_cls = padding_cls.index_copy_(0, slots, values).view(bs, num_dn, values.shape[-1])
    padding_bbox = dn_bbox.new_zeros(bs * num_dn, 4).index_copy_(0, slots, dn_bbox).view(bs, num_dn, 4)

    tgt_size = num_dn + num_queries
    # 去噪键只对同组查询可见，匹配键对所有查询可见。
    attn_mask = _denoising_mask(tgt_size, max_nums, num_group, class_embed.device)
    dn_meta = {"dn_num_group": num_group, "dn_num_split": [num_dn, num_queries]}
    if packed:
        # 图像、组内正查询和原始 GT 使用同一顺序。截取的 GT 索引直接在设备上读取。
        image = np.repeat(np.arange(bs), sizes * num_group)
        position = np.arange(len(image)) - starts[image] * num_group
        group, within = np.divmod(position, sizes[image])
        host = torch.empty((3, len(image)), dtype=torch.long, device="cpu", pin_memory=True)
        columns = host.numpy()
        columns[0] = image
        columns[1] = group * (2 * max_nums) + within
        columns[2] = starts[image] + within
        matches = host.to(gt_bbox.device, non_blocking=True)
        if gt_idx is not None:
            matches[2].copy_(gt_idx.index_select(0, matches[2]))
        dn_meta["dn_match_indices"] = matches
    else:
        pos_idx_cpu = torch.from_numpy(rows[::2])
        dn_meta["dn_pos_idx"] = [p.reshape(-1) for p in pos_idx_cpu.split(gt_groups, dim=1)]
        dn_meta["dn_gt_idx"] = list(gt_idx.split(list(gt_groups)))

    if cap_ready is not None:
        cap_ready.synchronize()
    return (
        padding_cls.to(class_embed.device),
        padding_bbox.to(class_embed.device),
        attn_mask,
        dn_meta,
    )
