"""比较同一 MSDA 接口的单尺度和多尺度训练耗时。用独立 Python 环境分别运行两个版本。"""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch_npu

from mmcv.ops import multi_scale_deformable_attn_npu


def measure(call):
    for _ in range(6):
        call()
    torch.npu.synchronize()
    samples = []
    for _ in range(7):
        start = time.perf_counter()
        for _ in range(6):
            call()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - start) * 1000 / 6)
    return samples


def benchmark(batch, queries, shapes, dtype):
    keys = sum(h * w for h, w in shapes)
    v = torch.randn(batch, keys, 8, 32, device="npu", dtype=dtype, requires_grad=True)
    loc = torch.rand(batch, queries, 8, len(shapes), 4, 2, device="npu", requires_grad=True)
    attn = torch.rand(*loc.shape[:-1], device="npu").flatten(-2).softmax(-1).reshape(loc.shape[:-1]).requires_grad_()
    dy = torch.randn(batch, queries, 256, device="npu", dtype=dtype)
    cache = {}

    def forward():
        return multi_scale_deformable_attn_npu(v, shapes, loc, attn, metadata_cache=cache)

    saved = forward()

    def backward():
        return torch.autograd.grad(saved, (v, loc, attn), dy, retain_graph=True)

    def train():
        return torch.autograd.grad(forward(), (v, loc, attn), dy)

    record = {"批量": batch, "查询": queries, "尺度": shapes, "特征": str(dtype), "采样精度": "FP32"}
    for name, call in (("前向", forward), ("反向", backward), ("前反向", train)):
        samples = measure(call)
        record[name] = {"毫秒": statistics.median(samples), "各块毫秒": samples}
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    torch.manual_seed(683)
    torch.npu.manual_seed(683)
    torch.npu.set_compile_mode(jit_compile=False)
    records = []
    for b, q, shapes in ((16, 500, [(80, 80), (40, 40), (20, 20)]),
                         (4, 25600, [(40, 40)]), (1, 300, [(80, 80), (40, 40), (20, 20)])):
        for dtype in (torch.float16, torch.bfloat16):
            row = benchmark(b, q, shapes, dtype)
            records.append(row)
            args.output.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")
            print(f"尺度数 {len(shapes)}，批量 {b}，查询 {q}，{dtype} 前反向 {row['前反向']['毫秒']:.3f} 毫秒", flush=True)
