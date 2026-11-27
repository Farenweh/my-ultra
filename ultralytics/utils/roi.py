# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""可微分的感兴趣区域采样。"""

from functools import lru_cache

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from torch.nn.modules.utils import _pair


class _NpuRoIAlign(torch.autograd.Function):
    """将 TorchNPU 的独立 RoIAlign 前向和反向接入 autograd。"""

    @staticmethod
    def forward(ctx, features, boxes, output_size, spatial_scale, sampling_ratio, aligned):
        from torch_npu import npu_roi_align

        ctx.shape = tuple(features.shape)
        ratio, mode = max(sampling_ratio, 0), 2 if aligned else 0
        ctx.options = output_size, spatial_scale, ratio, mode
        ctx.save_for_backward(boxes)
        if boxes.shape[0] == 0:
            return features.new_empty((0, features.shape[1], *output_size))
        return npu_roi_align(features, boxes, spatial_scale, *output_size, ratio, mode)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        from torch_npu import npu_roi_alignbk

        (boxes,) = ctx.saved_tensors
        (height, width), scale, ratio, mode = ctx.options
        if boxes.shape[0] == 0:
            grad_input = grad_output.new_zeros(ctx.shape)
        else:
            grad_input = npu_roi_alignbk(grad_output.contiguous(), boxes, ctx.shape, width, height, scale, ratio, mode)
        return grad_input, None, None, None, None, None


@lru_cache(maxsize=32)
def _roi_constants(batch, device):
    """缓存批次索引和替换退化框的坐标。"""
    with torch.inference_mode(False), torch.no_grad():
        indices = torch.arange(batch, dtype=torch.float32, device="cpu").to(device).view(batch, 1, 1)
        safe_box = torch.tensor([0, 0, 1, 1], dtype=torch.float32, device="cpu").to(device)
    return indices, safe_box


@lru_cache(maxsize=16)
def _get_npu_roi_packer(device):
    """按设备选择经过 910B2 验证的框打包核。"""
    if "910B2" not in torch.npu.get_device_name(device):
        return None
    try:
        from .roi_triton import pack_rois
    except ImportError:
        return None
    return pack_rois


def roi_align_batched(
    features, boxes, output_size, spatial_scale=1.0, sampling_ratio=-1, aligned=False, *, normalized_cxcywh=False
):
    """对每图等量的像素 xyxy 框或归一化 cxcywh 框池化，返回 [B*R,C,H,W]。"""
    if features.ndim != 4 or boxes.ndim != 3 or boxes.shape[0] != features.shape[0] or boxes.shape[-1] != 4:
        raise ValueError("features 必须为 [B,C,H,W]，boxes 必须为同一批次的 [B,R,4]。")
    native = (
        features.device.type == "npu"
        and features.device == boxes.device
        and features.dtype in (torch.float16, torch.float32)
        and (normalized_cxcywh or boxes.dtype == features.dtype)
        and not torch.jit.is_tracing()
        and not torch.onnx.is_in_onnx_export()
        and not getattr(getattr(torch, "compiler", None), "is_compiling", lambda: False)()
        and not getattr(torch.npu, "is_current_stream_capturing", lambda: False)()
    )
    mask_degenerate = aligned and sampling_ratio <= 0
    # 归一化且自适应对齐时，先转像素以保留半精度舍入后的退化框语义。
    pack_normalized = normalized_cxcywh and not mask_degenerate
    pack_adaptive = mask_degenerate and not normalized_cxcywh and 1e-4 <= spatial_scale <= 1e4
    if (
        native
        and (pack_normalized or pack_adaptive)
        and boxes.numel() > 0
        and boxes.dtype in (torch.float16, torch.float32)
        and (features.requires_grad or not boxes.requires_grad or not torch.is_grad_enabled())
    ):
        pack = _get_npu_roi_packer(features.device)
        if pack is not None:
            rois = pack(
                boxes, tuple(features.shape[-2:]), features.dtype, normalized_cxcywh, mask_degenerate, spatial_scale
            )
            if rois is not None:
                result = _NpuRoIAlign.apply(
                    features.float(), rois, _pair(output_size), spatial_scale, sampling_ratio, aligned
                )
                return result.to(features.dtype)

    if normalized_cxcywh:
        from ultralytics.utils.ops import xywh2xyxy

        height, width = features.shape[-2:]
        boxes = xywh2xyxy(boxes.to(features.dtype))
        boxes = boxes * boxes.new_tensor([width, height, width, height])
    if not native:
        from torchvision.ops import roi_align

        return roi_align(features, list(boxes.unbind(0)), output_size, spatial_scale, sampling_ratio, aligned)

    batch, count = boxes.shape[:2]
    indices, safe_box = _roi_constants(batch, boxes.device)
    boxes = boxes.float()
    if mask_degenerate:
        valid = (boxes[..., 2:] > boxes[..., :2]).all(dim=-1, keepdim=True)
        boxes = torch.where(valid, boxes, safe_box)
    rois = torch.cat((indices.expand(batch, count, 1), boxes), dim=-1).flatten(0, 1)

    result = _NpuRoIAlign.apply(features.float(), rois, _pair(output_size), spatial_scale, sampling_ratio, aligned)
    if mask_degenerate:
        result.masked_fill_(~valid.reshape(-1, 1, 1, 1), 0)
    return result.to(features.dtype)


@lru_cache(maxsize=32)
def _sampling_fraction(length, device, dtype):
    """重用同一输出轴的等距采样比例。"""
    with torch.inference_mode(False), torch.no_grad():
        steps = (torch.arange(length, dtype=dtype, device="cpu") + 0.5 * (length == 1)) / max(length - 1, 1)
        return steps.to(device)


@lru_cache(maxsize=1)
def _get_npu_crop_grid():
    """只为 NPU 裁剪加载可选的 Triton 网格。"""
    try:
        from .roi_triton import crop_grid
    except ImportError:
        return None
    return crop_grid


def roi_crop(features, boxes, output_size, extrapolation_value=0.0):
    """双线性裁剪 [B,C,H,W]，框为归一化 xyxy [B,R,4]，返回 [B,R,C,OH,OW]。

    采样对齐框的两个端点。输出轴长度为 1 时在框中心采样。越界点填外推值，
    特征和框坐标都可求梯度。
    """
    if features.ndim != 4 or boxes.ndim != 3 or boxes.shape[0] != features.shape[0] or boxes.shape[-1] != 4:
        raise ValueError("features 必须为 [B,C,H,W]，boxes 必须为同一批次的 [B,R,4]。")
    if features.device != boxes.device or not features.is_floating_point() or not boxes.is_floating_point():
        raise ValueError("features 和 boxes 必须是同一设备上的浮点张量。")
    oh, ow = _pair(output_size)
    if min(oh, ow) <= 0 or min(features.shape[-2:]) <= 0:
        raise ValueError("输入和输出的空间尺寸必须为正。")
    batch, channels, height, width = features.shape
    count = boxes.shape[1]
    if batch == 0 or count == 0:
        empty = features[:, None, :, :0, :0].expand(batch, count, channels, 0, 0)
        return empty.reshape(batch, count, channels, oh, ow) + boxes.sum().to(features.dtype)

    compute_dtype = torch.promote_types(features.dtype, boxes.dtype)
    if compute_dtype in (torch.float16, torch.bfloat16) and features.device.type in ("cpu", "npu"):
        compute_dtype = torch.float32
    boxes = boxes.to(compute_dtype)
    tracing = (
        torch.jit.is_tracing()
        or torch.onnx.is_in_onnx_export()
        or getattr(getattr(torch, "compiler", None), "is_compiling", lambda: False)()
    )
    if (
        features.device.type == "npu"
        and compute_dtype == torch.float32
        and extrapolation_value == 0
        and not tracing
        and oh * ow <= 4096
        and batch * count * oh * ow < 2**30
        and (not boxes.requires_grad or not torch.is_grad_enabled() or not torch.npu.matmul.allow_hf32)
        and not getattr(torch.npu, "is_current_stream_capturing", lambda: False)()
    ):
        make_grid = _get_npu_crop_grid()
        grid = make_grid(boxes, (oh, ow), (height, width)) if make_grid is not None else None
        if grid is not None:
            values = F.grid_sample(features.to(compute_dtype), grid, align_corners=True).to(features.dtype)
            return values.reshape(batch, channels, count, oh, ow).transpose(1, 2)

    x1, y1, x2, y2 = boxes.unbind(-1)
    fraction = _sampling_fraction.__wrapped__ if tracing else _sampling_fraction
    x_steps = fraction(ow, boxes.device, compute_dtype)
    y_steps = fraction(oh, boxes.device, compute_dtype)
    xs = torch.lerp(x1[..., None], x2[..., None], x_steps)
    ys = torch.lerp(y1[..., None], y2[..., None], y_steps)
    valid_x = (xs >= 0) & (xs <= 1) if width > 1 else torch.ones_like(xs, dtype=torch.bool)
    valid_y = (ys >= 0) & (ys <= 1) if height > 1 else torch.ones_like(ys, dtype=torch.bool)
    grid = torch.stack(
        (xs[..., None, :].expand(-1, -1, oh, -1), ys[..., None].expand(-1, -1, -1, ow)), dim=-1
    ).reshape(batch, count * oh, ow, 2)
    # 每图仅保留一份特征。把该图的所有框拼到采样网格的高度轴。
    grid = grid.mul(2).sub(1)
    valid = (valid_y[..., None] & valid_x[..., None, :]).reshape(batch, count * oh, ow)
    if extrapolation_value == 0.0:
        # 坐标 3 落在非单像素轴的完整零填充区域，直接在小网格上处理越界。
        grid = torch.where(valid[..., None], grid, 3.0)
    values = F.grid_sample(features.to(compute_dtype), grid, align_corners=True)
    if extrapolation_value != 0.0:
        values = torch.where(valid[:, None], values, extrapolation_value)
    values = values.to(features.dtype)
    return values.reshape(batch, channels, count, oh, ow).transpose(1, 2)
