# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.npu import scatter_nd_update_
from ultralytics.utils.ops import linear_sum_assignment, xywh2xyxy, xyxy2xywh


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
    max_nums = min(max(gt_groups), num_dn)
    if max_nums == 0:
        return None, None, None, None

    num_group = num_dn // max_nums  # always >= 1, because max_nums is capped at num_dn
    # Pad gt to max_num of a batch
    bs = len(gt_groups)
    gt_cls = batch["cls"]  # (bs*num, )
    gt_bbox = batch["bboxes"]  # bs*num, 4
    b_idx = batch["batch_idx"]

    # Denoise a random subset of any image carrying more than num_dn boxes. Uncapped, num_group collapses to 1
    # and a 700-box image emits 1400 denoising queries against the 2 * num_dn budget, growing decoder self-attention
    # quadratically. The subset is redrawn on every call, so all boxes are still denoised across training.
    if max(gt_groups) > max_nums:
        offsets = torch.as_tensor([0, *gt_groups[:-1]]).cumsum_(0)
        gt_idx = torch.cat(
            [torch.randperm(n, device=gt_bbox.device)[:max_nums].sort().values + o for n, o in zip(gt_groups, offsets)]
        )
        gt_cls, gt_bbox, b_idx = gt_cls[gt_idx], gt_bbox[gt_idx], b_idx[gt_idx]
        gt_groups = [min(n, max_nums) for n in gt_groups]
        gt_idx = gt_idx.cpu()
    else:
        gt_idx = torch.arange(sum(gt_groups), dtype=torch.long, device="cpu")
    total_num = sum(gt_groups)

    # Each group has positive and negative queries
    dn_cls = gt_cls.repeat(2 * num_group)  # (2*num_group*bs*num, )
    dn_bbox = gt_bbox.repeat(2 * num_group, 1)  # 2*num_group*bs*num, 4
    dn_b_idx = b_idx.repeat(2 * num_group).view(-1)  # (2*num_group*bs*num, )

    if cls_noise_ratio > 0:
        # Apply class label noise to half of the samples
        mask = torch.rand(dn_cls.shape, device=dn_cls.device) < (cls_noise_ratio * 0.5)
        new_label = torch.randint(0, num_classes, dn_cls.shape, dtype=dn_cls.dtype, device=dn_cls.device)
        dn_cls = torch.where(mask, new_label, dn_cls)

    if box_noise_scale > 0:
        known_bbox = xywh2xyxy(dn_bbox)

        half_wh = dn_bbox[..., 2:] * (0.5 * box_noise_scale)
        diff = torch.cat((half_wh, half_wh), dim=-1)  # 2*num_group*bs*num, 4

        rand_sign = torch.randint_like(dn_bbox, 0, 2) * 2.0 - 1.0
        rand_part = torch.rand_like(dn_bbox)
        # 每组按正、负样本交替排列，组内后半段才是负样本。
        neg_mask = (
            torch.arange(dn_bbox.shape[0], dtype=torch.long, device=dn_bbox.device) % (2 * total_num) >= total_num
        ).to(dtype=rand_part.dtype)
        rand_part = rand_part + neg_mask.unsqueeze(-1)
        rand_part *= rand_sign
        known_bbox += rand_part * diff
        known_bbox.clip_(min=0.0, max=1.0)
        dn_bbox = xyxy2xywh(known_bbox)
        dn_bbox = torch.logit(dn_bbox, eps=1e-6)  # inverse sigmoid

    num_dn = int(max_nums * 2 * num_group)  # total denoising queries
    dn_cls_embed = class_embed[dn_cls]  # bs*num * 2 * num_group, 256
    padding_cls = torch.zeros(bs, num_dn, dn_cls_embed.shape[-1], device=gt_cls.device, dtype=dn_cls_embed.dtype)
    padding_bbox = torch.zeros(bs, num_dn, 4, device=gt_bbox.device, dtype=dn_bbox.dtype)

    # 保留上游去噪目标截断，并在 CPU 批量构造正样本索引。
    gt_groups_cpu = torch.as_tensor(gt_groups, dtype=torch.long)
    local_indices_cpu = torch.arange(max_nums, dtype=torch.long).unsqueeze(0).expand(bs, -1)
    map_indices = local_indices_cpu[local_indices_cpu < gt_groups_cpu.unsqueeze(1)]
    group_offsets_cpu = max_nums * 2 * torch.arange(num_group, dtype=torch.long).unsqueeze(1)
    pos_idx_cpu = map_indices.unsqueeze(0) + group_offsets_cpu
    dn_pos_idx = [p.reshape(-1) for p in pos_idx_cpu.split(list(gt_groups), dim=1)]

    all_offsets = max_nums * torch.arange(2 * num_group, dtype=torch.long).unsqueeze(1)
    map_indices = (map_indices.unsqueeze(0) + all_offsets).reshape(-1).to(gt_bbox.device)
    scatter_indices = torch.stack((dn_b_idx, map_indices), dim=-1)
    scatter_nd_update_(padding_cls, scatter_indices, dn_cls_embed)
    scatter_nd_update_(padding_bbox, scatter_indices, dn_bbox)

    tgt_size = num_dn + num_queries
    # 去噪键只对同组查询可见，匹配键对所有查询可见。
    group = torch.arange(tgt_size, device=class_embed.device) // (2 * max_nums)
    attn_mask = (group[None, :] < num_group) & (group[:, None] != group[None, :])
    dn_meta = {
        "dn_pos_idx": dn_pos_idx,
        "dn_gt_idx": list(gt_idx.split(list(gt_groups))),  # gt each denoising query reconstructs
        "dn_num_group": num_group,
        "dn_num_split": [num_dn, num_queries],
    }

    return (
        padding_cls.to(class_embed.device),
        padding_bbox.to(class_embed.device),
        attn_mask,
        dn_meta,
    )
