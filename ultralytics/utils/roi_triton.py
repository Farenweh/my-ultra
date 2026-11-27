# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""昇腾 RoIAlign 的框打包以及 RoICrop 的网格生成和坐标梯度。"""

from functools import lru_cache

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.compiler.errors import CompilationError, MLIRCompilationError

from ultralytics.utils import LOGGER


def _strided_boxes(boxes):
    """将分形等私有格式转换为可按 PyTorch stride 寻址的存储。"""
    import torch_npu

    if torch_npu.get_npu_format(boxes) in (torch_npu.Format.ND, torch_npu.Format.NCHW):
        return boxes
    return torch_npu.npu_format_cast(boxes, 2)


@triton.jit
def _pack_rois(
    boxes, output, count: tl.constexpr, total: tl.constexpr, stride_b: tl.constexpr,
    stride_r: tl.constexpr, stride_xy: tl.constexpr, height: tl.constexpr, width: tl.constexpr,
    normalized: tl.constexpr, half: tl.constexpr, guard_empty: tl.constexpr, spatial_scale: tl.constexpr,
    tile: tl.constexpr,
):
    element = tl.program_id(0) * tile + tl.arange(0, tile)
    active = element < total * 5
    roi = element // 5
    batch = roi // count
    field = element % 5
    start = batch * stride_b + (roi % count) * stride_r
    axis = tl.where((field == 2) | (field == 4), 1, 0)
    lo = tl.load(boxes + start + axis * stride_xy, active, 0).to(tl.float32)
    hi = tl.load(boxes + start + (axis + 2) * stride_xy, active, 0).to(tl.float32)
    if normalized:
        # 保留原始 PyTorch 路径在半精度转换、加减和像素缩放各步的舍入。
        if half:
            lo = lo.to(tl.float16).to(tl.float32)
            hi = hi.to(tl.float16).to(tl.float32)
        radius = hi * 0.5
        if half:
            radius = radius.to(tl.float16).to(tl.float32)
        corner = tl.where(field >= 3, lo + radius, lo - radius)
        extent = tl.where(axis == 0, width, height).to(tl.float32)
        if half:
            corner = corner.to(tl.float16).to(tl.float32)
            extent = extent.to(tl.float16).to(tl.float32)
        coord = corner * extent
        if half:
            coord = coord.to(tl.float16).to(tl.float32)
    else:
        coord = tl.where(field >= 3, hi, lo)
    if guard_empty:
        # 在特征图之外构造正面积占位框，退化 ROI 的前向与反向均为零。
        x1 = tl.load(boxes + start, active, 0)
        y1 = tl.load(boxes + start + stride_xy, active, 0)
        x2 = tl.load(boxes + start + 2 * stride_xy, active, 0)
        y2 = tl.load(boxes + start + 3 * stride_xy, active, 0)
        outside = tl.where(field >= 3, -2.0 / spatial_scale, -4.0 / spatial_scale)
        coord = tl.where((x2 > x1) & (y2 > y1), coord, outside)
    tl.store(output + element, tl.where(field == 0, batch.to(tl.float32), coord), active)


def pack_rois(boxes, feature_shape, feature_dtype, normalized, guard_empty, spatial_scale):
    """将每图等量的框写为 CANN 的 [B*R,5]，支持转置后的非连续输入。"""
    batch, count = boxes.shape[:2]
    total = batch * count
    boxes = _strided_boxes(boxes)
    if total * 5 >= 2**31 or sum((dim - 1) * step for dim, step in zip(boxes.shape, boxes.stride())) >= 2**31:
        return None
    key = ("align", boxes.device, boxes.shape, boxes.stride(), feature_shape, feature_dtype, normalized,
           guard_empty, spatial_scale)
    if key in _FAILED_SHAPES:
        return None
    try:
        packed = torch.empty((total, 5), device=boxes.device, dtype=torch.float32)
        _pack_rois[(triton.cdiv(total * 5, 128),)](
            boxes, packed, count, total, *boxes.stride(), *feature_shape, normalized,
            feature_dtype == torch.float16, guard_empty, spatial_scale, 128, enable_fp_fusion=False,
        )
        return packed
    except (CompilationError, MLIRCompilationError) as error:
        _record_failure(key, "RoIAlign 框打包", error)
        return None


@triton.jit
def _grid(
    boxes, output, validity, save_valid: tl.constexpr, total: tl.constexpr, oh: tl.constexpr, ow: tl.constexpr,
    height: tl.constexpr, width: tl.constexpr, tile: tl.constexpr,
):
    position = tl.program_id(0) * tile + tl.arange(0, tile)
    mask = position < total
    box = position // (oh * ow) * 4
    fy = (position % (oh * ow) // ow).to(tl.float32) / (oh - 1) if oh > 1 else 0.5
    fx = (position % ow).to(tl.float32) / (ow - 1) if ow > 1 else 0.5
    x1 = tl.load(boxes + box, mask, 0)
    y1 = tl.load(boxes + box + 1, mask, 0)
    x2 = tl.load(boxes + box + 2, mask, 0)
    y2 = tl.load(boxes + box + 3, mask, 0)
    x = (1 - fx) * x1 + fx * x2
    y = (1 - fy) * y1 + fy * y2
    valid_x = (x >= 0) & (x <= 1) if width > 1 else mask
    valid_y = (y >= 0) & (y <= 1) if height > 1 else mask
    valid = valid_x & valid_y
    if save_valid:
        tl.store(validity + position, valid, mask)
    tl.store(output + 2 * position, tl.where(valid, 2 * x - 1, 3.0), mask)
    tl.store(output + 2 * position + 1, tl.where(valid, 2 * y - 1, 3.0), mask)


@lru_cache(maxsize=32)
def _coefficients(oh, ow, device):
    """缓存从采样点的 x/y 梯度归约到框四个端点的系数。"""
    with torch.inference_mode(False), torch.no_grad():
        x = (torch.arange(ow, dtype=torch.float32) + 0.5 * (ow == 1)) / max(ow - 1, 1)
        y = (torch.arange(oh, dtype=torch.float32) + 0.5 * (oh == 1)) / max(oh - 1, 1)
        factors = torch.zeros((oh, ow, 2, 4), dtype=torch.float32)
        factors[..., 0, 0] = 2 * (1 - x)
        factors[..., 1, 1] = 2 * (1 - y[:, None])
        factors[..., 0, 2] = 2 * x
        factors[..., 1, 3] = 2 * y[:, None]
        return factors.reshape(oh * ow * 2, 4).to(device)


class _CropGrid(torch.autograd.Function):
    @staticmethod
    def forward(ctx, boxes, output_size, image_size):
        batch, count = boxes.shape[:2]
        oh, ow = output_size
        grid = boxes.new_empty((batch, count * oh, ow, 2))
        total = batch * count * oh * ow
        need_valid = ctx.needs_input_grad[0]
        validity = torch.empty((batch, count * oh, ow, 1), device=boxes.device, dtype=torch.bool) if need_valid else None
        _grid[(triton.cdiv(total, 256),)](
            boxes, grid, validity if need_valid else grid, need_valid, total, oh, ow, *image_size, 256, enable_fp_fusion=False
        )
        ctx.save_for_backward(validity)
        ctx.box_shape, ctx.output_size = boxes.shape, output_size
        return grid

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        (valid,) = ctx.saved_tensors
        batch, count = ctx.box_shape[:2]
        oh, ow = ctx.output_size
        packed = torch.where(valid, grad_output, 0.0).reshape(batch * count, oh * ow * 2)
        with torch.autocast("npu", enabled=False):
            grad_boxes = packed @ _coefficients(oh, ow, grad_output.device)
        return grad_boxes.reshape(ctx.box_shape), None, None


_FAILED_SHAPES = set()


def _record_failure(key, name, error):
    detail = str(error).strip().partition("\n")[0]
    LOGGER.warning(f"{name}编译失败，使用 PyTorch 实现。{detail}")
    if len(_FAILED_SHAPES) >= 32:
        _FAILED_SHAPES.clear()
    _FAILED_SHAPES.add(key)


def crop_grid(boxes, output_size, image_size):
    """在支持的配置上融合网格生成，编译不支持的尺寸交给 PyTorch。"""
    key = (boxes.device, boxes.shape, output_size, image_size)
    if key in _FAILED_SHAPES:
        return None
    try:
        return _CropGrid.apply(_strided_boxes(boxes).contiguous(), output_size, image_size)
    except (CompilationError, MLIRCompilationError) as error:
        _record_failure(key, "RoICrop 网格", error)
        return None
