"""在 910B2 上用同卡 ABBA 比较 RoIAlign 和 RoICrop 训练耗时及峰值显存。"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F
import torch_npu
from torchvision.ops import roi_align

from ultralytics.utils.ops import xywh2xyxy
from ultralytics.utils.roi import roi_align_batched, roi_crop


def measure(fn, warmup, blocks, repeats):
    """计时包含前向、反向和 Python 提交，按块同步。"""
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    allocated = torch.npu.memory_allocated()
    samples = []
    for _ in range(blocks):
        start = perf_counter()
        for _ in range(repeats):
            fn()
        torch.npu.synchronize()
        samples.append((perf_counter() - start) * 1000 / repeats)
    return {
        "中位毫秒": statistics.median(samples),
        "峰值新增MiB": (torch.npu.max_memory_allocated() - allocated) / 2**20,
        "样本毫秒": samples,
    }


def boxes_for(batch, count, device):
    """生成相同图像内分布的重叠框。"""
    start = torch.rand(batch, count, 2, device=device) * 0.65
    extent = 0.04 + torch.rand_like(start) * 0.29
    return torch.cat((start, start + extent), dim=-1)


def crop_unbatched(features, boxes, size):
    """基线将每个框对应的输入特征展开为独立样本，再用 grid_sample。"""
    batch, channels = features.shape[:2]
    count = boxes.shape[1]
    h, w = size
    x1, y1, x2, y2 = boxes.unbind(-1)
    xs = torch.lerp(x1[..., None], x2[..., None], torch.linspace(0, 1, w, device=boxes.device))
    ys = torch.lerp(y1[..., None], y2[..., None], torch.linspace(0, 1, h, device=boxes.device))
    grid = torch.stack(
        (xs[..., None, :].expand(-1, -1, h, -1), ys[..., None].expand(-1, -1, -1, w)), dim=-1
    ).reshape(batch * count, h, w, 2)
    sampled = F.grid_sample(features.repeat_interleave(count, dim=0), grid * 2 - 1, align_corners=True)
    valid = ((grid >= 0) & (grid <= 1)).all(-1)[:, None]
    return torch.where(valid, sampled, 0.0).reshape(batch, count, channels, h, w)


def roi_cases(baseline_name):
    """覆盖少量提示框、固定采样的候选框和高分辨率掩码池化。"""
    configurations = (
        (2, 4, 40, (7, 7), -1, False),
        (2, 128, 80, (7, 7), 2, True),
        (2, 128, 80, (14, 14), -1, True),
    )
    if baseline_name == "mmcv":
        from mmcv.ops import roi_align as legacy_roi_align

    for batch, count, side, size, ratio, aligned in configurations:
        # MMCV 的旧版 NPU 封装会为每次未对齐调用打日志，原生路径对比统一使用 aligned=True。
        aligned = aligned or baseline_name == "mmcv"
        features = torch.randn(batch, 256, side, side, device="npu", requires_grad=True)
        boxes = boxes_for(batch, count, features.device) * side
        gradient = torch.randn(batch * count, 256, *size, device=features.device)

        def train(operator):
            y = operator(features, boxes, size, 1.0, ratio, aligned)
            return torch.autograd.grad(y, features, gradient)

        def torchvision_op(x, r, *args):
            return roi_align(x, list(r.unbind(0)), *args)

        def mmcv_op(x, rois, output, scale, sampling, do_align):
            b, k = rois.shape[:2]
            index = torch.arange(b, device=rois.device, dtype=rois.dtype).view(b, 1, 1).expand(b, k, 1)
            rois = torch.cat((index, rois), dim=-1).flatten(0, 1)
            return legacy_roi_align(x, rois, output, scale, max(0, sampling), "avg", do_align)

        baseline = mmcv_op if baseline_name == "mmcv" else torchvision_op
        yield (batch, count, side, size, ratio, aligned), train, baseline, roi_align_batched


def sam_pool_cases():
    """与逐步转换像素框后调用原生 NPU 池化比较，输入保持 SAM3 的 R,B,4 布局。"""
    for count in (1, 4, 32, 128):
        batch, side = 2, 40 if count <= 4 else 80
        features = torch.randn(batch, 256, side, side, device="npu", requires_grad=True)
        xyxy = boxes_for(count, batch, features.device)
        lo, hi = xyxy.split(2, dim=-1)
        boxes = torch.cat(((lo + hi) * 0.5, hi - lo), dim=-1)
        gradient = torch.randn(batch * count, 256, 7, 7, device=features.device)

        def train(operator):
            y = operator(features, boxes)
            return torch.autograd.grad(y, features, gradient)

        def baseline(x, prompts):
            pixels = xywh2xyxy(prompts.to(x.dtype))
            height, width = x.shape[-2:]
            scale = torch.tensor([width, height, width, height], dtype=x.dtype).to(x.device, non_blocking=True)
            return roi_align_batched(x, (pixels * scale).transpose(0, 1), 7)

        def candidate(x, prompts):
            return roi_align_batched(x, prompts.transpose(0, 1), 7, normalized_cxcywh=True)

        yield (batch, count, side, (7, 7)), train, baseline, candidate


def crop_cases():
    """覆盖低框数提示、一般和较密集的裁剪。"""
    for batch, count, side, size in (
        (2, 4, 40, (7, 7)),
        (2, 32, 80, (14, 14)),
        (2, 96, 80, (14, 14)),
    ):
        features = torch.randn(batch, 256, side, side, device="npu", requires_grad=True)
        boxes = boxes_for(batch, count, features.device).requires_grad_()
        gradient = torch.randn(batch, count, 256, *size, device=features.device)

        def train(operator):
            y = operator(features, boxes, size)
            return torch.autograd.grad(y, (features, boxes), gradient)

        yield (batch, count, side, size), train, crop_unbatched, roi_crop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", choices=("align", "crop", "sam-pool"), required=True)
    parser.add_argument("--roi-baseline", choices=("torchvision", "mmcv"), default="torchvision")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--blocks", type=int, default=7)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(6146)
    torch.npu.set_device(0)
    torch_npu.npu.set_compile_mode(jit_compile=False)
    cases = {
        "align": lambda: roi_cases(args.roi_baseline),
        "crop": crop_cases,
        "sam-pool": sam_pool_cases,
    }[args.operator]()
    results = []
    for config, train, baseline, candidate in cases:
        for label, impl in (("基线", baseline), ("优化", candidate), ("优化", candidate), ("基线", baseline)):
            timings = measure(lambda: train(impl), args.warmup, args.blocks, args.repeats)
            record = {"配置": config, "版本": label, **timings}
            print(record, flush=True)
            results.append(record)
            args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
