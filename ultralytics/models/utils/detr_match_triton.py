# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""以有效目标为行，融合计算 FP32 分类、L1 和 GIoU 代价。"""

from collections import deque

import numpy as np
import torch
import torch_npu
import triton
import triton.language as tl
from triton.compiler.errors import CompilationError, MLIRCompilationError
from triton.runtime.errors import OutOfResources


_cost_compile_failures = deque(maxlen=64)
_noise_compile_failures = deque(maxlen=16)


@triton.jit
def _packed_cost_kernel(
    boxes, scores, targets, labels, owners, output, queries: tl.constexpr, classes: tl.constexpr, total_targets, batch,
    alpha: tl.constexpr, class_gain: tl.constexpr, bbox_gain: tl.constexpr, giou_gain: tl.constexpr,
    focal: tl.constexpr, block: tl.constexpr,
):
    index = tl.program_id(0) * block + tl.arange(0, block)
    plane = total_targets * queries
    valid = index < plane
    target = index // queries
    query = index % queries
    layer = tl.program_id(1)
    image = layer * batch + tl.load(owners + target, valid, 0)
    label = tl.load(labels + target, valid, 0)
    valid_label = (label >= 0) & (label < classes)
    pred_offset = (image * queries + query) * 4
    x = tl.load(boxes + pred_offset, valid, 0).to(tl.float32)
    y = tl.load(boxes + pred_offset + 1, valid, 0).to(tl.float32)
    w = tl.load(boxes + pred_offset + 2, valid, 0).to(tl.float32)
    h = tl.load(boxes + pred_offset + 3, valid, 0).to(tl.float32)
    gx = tl.load(targets + target * 4, valid, 0)
    gy = tl.load(targets + target * 4 + 1, valid, 0)
    gw = tl.load(targets + target * 4 + 2, valid, 0)
    gh = tl.load(targets + target * 4 + 3, valid, 0)

    score_offset = (image * classes + label.to(tl.int32)) * queries + query
    prob = tl.load(scores + score_offset, valid & valid_label, 0)
    if focal:
        neg = (1.0 - alpha) * (prob * prob) * (-tl.log(1.0 - prob + 1e-8))
        pos = alpha * ((1.0 - prob) * (1.0 - prob)) * (-tl.log(prob + 1e-8))
        cls = pos - neg
    else:
        cls = -prob

    gt_dtype: tl.constexpr = targets.dtype.element_ty
    gx, gy = gx.to(tl.float32), gy.to(tl.float32)
    gw, gh = gw.to(tl.float32), gh.to(tl.float32)
    l1 = (tl.abs(x - gx) + tl.abs(y - gy)) + (tl.abs(w - gw) + tl.abs(h - gh))

    # L1 惩罚原始宽高，GIoU 按与 PyTorch 路径相同的非负宽高计算几何。
    w, h = tl.maximum(w, 0.0), tl.maximum(h, 0.0)
    gw, gh = tl.maximum(gw, 0.0), tl.maximum(gh, 0.0)
    left, right = x - w * 0.5, x + w * 0.5
    top, bottom = y - h * 0.5, y + h * 0.5
    gt_half_w = (gw * 0.5).to(gt_dtype).to(tl.float32)
    gt_half_h = (gh * 0.5).to(gt_dtype).to(tl.float32)
    gt_left = (gx - gt_half_w).to(gt_dtype).to(tl.float32)
    gt_right = (gx + gt_half_w).to(gt_dtype).to(tl.float32)
    gt_top = (gy - gt_half_h).to(gt_dtype).to(tl.float32)
    gt_bottom = (gy + gt_half_h).to(gt_dtype).to(tl.float32)
    gt_area = (gw * gh).to(gt_dtype).to(tl.float32)
    iw = tl.maximum(0.0, tl.minimum(right, gt_right) - tl.maximum(left, gt_left))
    ih = tl.maximum(0.0, tl.minimum(bottom, gt_bottom) - tl.maximum(top, gt_top))
    intersection = iw * ih
    union = (w * h + gt_area) - intersection + 1e-7
    cw = tl.maximum(right, gt_right) - tl.minimum(left, gt_left)
    ch = tl.maximum(bottom, gt_bottom) - tl.minimum(top, gt_top)
    enclosing = cw * ch + 1e-7
    giou_cost = 1.0 - (intersection / union - (enclosing - union) / enclosing)
    cost = (cls * class_gain + l1 * bbox_gain) + giou_cost * giou_gain
    cost = tl.where(tl.abs(cost) < float("inf"), cost, 0.0)
    # 非法类别留给主机求解器报错，避免读取无效的设备地址。
    tl.store(output + layer * plane + index, tl.where(valid_label, cost, float("nan")), valid)


def _planar(tensor):
    if torch_npu.get_npu_format(tensor) not in (0, 2):
        tensor = torch_npu.npu_format_cast(tensor, 2)
    return tensor.contiguous()


def packed_cost(matcher, boxes, scores, targets, labels, counts):
    """各层只读一份框和类别，输出形状为 [预测层, 有效目标总数, 查询数]。"""
    layers, batch, queries, classes = scores.shape
    total = len(targets)
    numel = layers * total * queries
    dtypes = (torch.float16, torch.bfloat16, torch.float32)
    block = 1024
    if (
        targets.dtype not in dtypes
        or boxes.dtype not in dtypes
        or scores.dtype not in dtypes
        or labels.dtype != torch.long
        or max(boxes.numel(), scores.numel(), targets.numel(), numel) > 2**31 - block
    ):
        return None
    gains = tuple(matcher.cost_gain[key] for key in ("class", "bbox", "giou"))
    signature = (boxes.device, boxes.dtype, targets.dtype, queries, classes, matcher.use_fl, matcher.gamma == 2, matcher.alpha, gains)
    if signature in _cost_compile_failures:
        return None
    owners = torch.from_numpy(np.repeat(np.arange(batch, dtype=np.int32), counts))
    owners = owners.pin_memory().to(scores.device, non_blocking=True)
    # 保留 TorchNPU 的 FP32 激活和四项求和次序，避免近等价边因单精度舍入换位。
    scores = scores.detach().float()
    probabilities = scores.sigmoid() if matcher.use_fl else scores.softmax(-1)
    fused_focal = matcher.use_fl and matcher.gamma == 2
    if matcher.use_fl and not fused_focal:
        # 非平方的幂沿用 PyTorch 在该芯片上的舍入；按类别预计算后再索引。
        negative = (1 - matcher.alpha) * probabilities.pow(matcher.gamma) * (-(1 - probabilities + 1e-8).log())
        positive = matcher.alpha * (1 - probabilities).pow(matcher.gamma) * (-(probabilities + 1e-8).log())
        probabilities = -(positive - negative)
    probabilities = _planar(probabilities.transpose(-2, -1))
    result = torch.empty((layers, total, queries), device=boxes.device, dtype=torch.float32)
    try:
        _packed_cost_kernel[(triton.cdiv(total * queries, block), layers)](
            _planar(boxes), probabilities, _planar(targets), _planar(labels), owners, result,
            queries, classes, total, batch, matcher.alpha, *gains, fused_focal, block, enable_fp_fusion=False,
        )
    except (CompilationError, MLIRCompilationError, OutOfResources):
        _cost_compile_failures.append(signature)
        return None
    return result


@triton.jit
def _perturb_boxes_kernel(targets, bits, magnitude, output, numel, total, radius_scale, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < numel
    row = index // 4
    coordinate = index % 4
    axis = coordinate % 2
    gt = row % total
    negative = (row // total) % 2
    dtype: tl.constexpr = targets.dtype.element_ty
    center = tl.load(targets + gt * 4 + axis, valid, 0).to(tl.float32)
    size = tl.load(targets + gt * 4 + axis + 2, valid, 0).to(tl.float32)
    half = (size * 0.5).to(dtype).to(tl.float32)
    radius = (size * radius_scale).to(dtype).to(tl.float32)
    lo = (center - half).to(dtype).to(tl.float32)
    hi = (center + half).to(dtype).to(tl.float32)
    lo_index = row * 4 + axis
    hi_index = lo_index + 2
    lo_noise = (tl.load(magnitude + lo_index, valid, 0).to(tl.float32) + negative).to(dtype).to(tl.float32)
    hi_noise = (tl.load(magnitude + hi_index, valid, 0).to(tl.float32) + negative).to(dtype).to(tl.float32)
    lo_sign = tl.load(bits + lo_index, valid, 0).to(tl.float32) * 2.0 - 1.0
    hi_sign = tl.load(bits + hi_index, valid, 0).to(tl.float32) * 2.0 - 1.0
    lo = (lo + (lo_noise * lo_sign * radius).to(dtype).to(tl.float32)).to(dtype).to(tl.float32)
    hi = (hi + (hi_noise * hi_sign * radius).to(dtype).to(tl.float32)).to(dtype).to(tl.float32)
    lo = tl.where(lo == lo, tl.minimum(1.0, tl.maximum(0.0, lo)), lo)
    hi = tl.where(hi == hi, tl.minimum(1.0, tl.maximum(0.0, hi)), hi)
    value = tl.where(coordinate < 2, (lo + hi).to(dtype).to(tl.float32) * 0.5, hi - lo)
    tl.store(output + index, value, valid)


def perturb_boxes(targets, bits, magnitude, scale):
    """融合几何扰动，随机抽样和最终 logit 均沿用 PyTorch。"""
    block = 512
    if targets.dtype not in (torch.float16, torch.bfloat16, torch.float32) or magnitude.numel() > 2**31 - block:
        return None
    signature = (targets.device, targets.dtype)
    if signature in _noise_compile_failures:
        return None
    output = torch.empty(magnitude.shape, dtype=magnitude.dtype, device=magnitude.device)
    try:
        _perturb_boxes_kernel[(triton.cdiv(output.numel(), block),)](
            _planar(targets), _planar(bits), _planar(magnitude), output, output.numel(), len(targets),
            0.5 * scale, block, enable_fp_fusion=False,
        )
    except (CompilationError, MLIRCompilationError, OutOfResources):
        _noise_compile_failures.append(signature)
        return None
    return torch.logit(output, eps=1e-6)
