"""在单张 910B2 上计时检测训练步，包含输入传输、损失、反向、融合 AdamW、裁剪和 EMA。"""

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace


MODELS = {
    "yolo": ("yolo26l.yaml", None),
    "rt": ("rtdetr-l.yaml", None),
    "dyolo": (None, 0),
    "drt": (None, 1),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="包含 ultralytics 的基线或候选源码根目录")
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model-config", type=Path, help="模型 YAML 路径，dyolo 和 drt 必须提供")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--steps", type=int, default=6, help="每个计时块包含的步数")
    parser.add_argument("--nd", action="store_true", help="关闭私有格式")
    parser.add_argument("--bf16", action="store_true", help="使用 BF16 AMP")
    parser.add_argument("--loss-scale", type=float, default=128.0, help="FP16 动态缩放初值")
    args = parser.parse_args()
    if min(args.batch, args.size, args.warmup, args.blocks, args.steps) <= 0:
        parser.error("批量、尺寸、预热步数、计时块数和每块步数必须为正整数")
    if args.loss_scale <= 0:
        parser.error("FP16 动态缩放初值必须为正数")
    if args.model_config is None:
        if MODELS[args.model][0] is None:
            parser.error(f"{args.model} 需要通过 --model-config 指定模型 YAML")
    elif not args.model_config.is_file():
        parser.error(f"找不到模型配置文件 {args.model_config}")
    return args


def run(args):
    os.environ.setdefault("TASK_QUEUE_ENABLE", "2")
    sys.path.insert(0, str(args.source.resolve()))
    import torch
    import torch_npu
    import ultralytics
    from ultralytics import RTDETR, YOLO
    from ultralytics.models.yolo.detect.train import DetectionTrainer
    from ultralytics.utils import DEFAULT_CFG
    from ultralytics.utils.torch_utils import ModelEMA

    torch.manual_seed(73)
    torch.npu.set_device(0)
    torch.npu.manual_seed(73)
    torch.npu.config.allow_internal_format = not args.nd
    torch.npu.set_compile_mode(jit_compile=False)
    config, frozen_layer = MODELS[args.model]
    if args.model_config is not None:
        config = str(args.model_config.resolve())
    wrapper = (RTDETR if args.model in {"rt", "drt"} else YOLO)(config)
    model = wrapper.model
    model.args = DEFAULT_CFG
    model.nc = model.model[-1].nc
    model = model.npu().train()
    if frozen_layer is not None:
        model.model[frozen_layer].requires_grad_(False)
    optimizer = torch_npu.optim.NpuFusedAdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    ema = ModelEMA(model)
    scaler = torch_npu.npu.amp.GradScaler(init_scale=args.loss_scale, enabled=not args.bf16)
    dtype = torch.bfloat16 if args.bf16 else torch.float16
    trainer = SimpleNamespace(device=torch.device("npu:0"), args=SimpleNamespace(multi_scale=0))

    generator = torch.Generator().manual_seed(12)
    batches = []
    for step in range(2):
        counts = torch.tensor([4 + (i * 3 + step) % 9 for i in range(args.batch)])
        count = int(counts.sum())
        image = torch.randint(0, 256, (args.batch, 3, args.size, args.size), dtype=torch.uint8, generator=generator)
        labels = torch.randint(0, model.nc, (count, 1), generator=generator).float()
        centers = torch.rand(count, 2, generator=generator) * 0.7 + 0.15
        sizes = torch.rand(count, 2, generator=generator) * 0.18 + 0.02
        batches.append(
            {
                "img": image.pin_memory(),
                "batch_idx": torch.arange(args.batch).repeat_interleave(counts).float().pin_memory(),
                "cls": labels.pin_memory(),
                "bboxes": torch.cat([centers, sizes], dim=1).pin_memory(),
            }
        )

    def train_step(i, phases=None):
        def record(name, operation):
            if phases is None:
                return operation()
            start = time.perf_counter()
            value = operation()
            torch.npu.synchronize()
            phases[name].append((time.perf_counter() - start) * 1000)
            return value

        optimizer.zero_grad()
        batch = record("输入", lambda: DetectionTrainer.preprocess_batch(trainer, dict(batches[i % 2])))

        def forward():
            with torch.autocast("npu", dtype=dtype):
                loss, _ = model(batch)
            return loss.sum()

        def update():
            scaler.unscale_(optimizer)
            optimizer.clip_grad_norm_fused_(10.0)
            scaler.step(optimizer)
            scaler.update()

        loss = record("前向及损失", forward)
        record("反向", lambda: scaler.scale(loss).backward())
        record("裁剪与更新", update)
        record("EMA", lambda: ema.update(model))
        return loss.detach()

    def update_count():
        return max(int(state["step"]) for state in optimizer.state.values() if "step" in state)

    for i in range(args.warmup):
        train_step(i)
    torch.npu.synchronize()
    initial = update_count()
    torch.npu.reset_peak_memory_stats()
    blocks = []
    for block in range(args.blocks):
        start = time.perf_counter()
        for j in range(args.steps):
            loss = train_step(args.warmup + block * args.steps + j)
        torch.npu.synchronize()
        blocks.append((time.perf_counter() - start) * 1000 / args.steps)
    updates = update_count() - initial
    if updates != args.blocks * args.steps or not torch.isfinite(loss).item():
        raise RuntimeError(f"计时区间的有效更新次数为 {updates}，最后一步损失为 {float(loss)}")
    peak = torch.npu.max_memory_allocated() / 2**20
    phases = {name: [] for name in ("输入", "前向及损失", "反向", "裁剪与更新", "EMA")}
    for i in range(3):
        train_step(i, phases)
    median = statistics.median(blocks)
    return {
        "配置": config,
        "精度": "BF16" if args.bf16 else "FP16",
        "初始损失缩放": None if args.bf16 else args.loss_scale,
        "私有格式": not args.nd,
        "源码": ultralytics.__file__,
        "batch": args.batch,
        "尺寸": args.size,
        "冻结参数": sum(p.numel() for p in model.parameters() if not p.requires_grad),
        "计时块ms": blocks,
        "整步ms": median,
        "images/s": args.batch * 1000 / median,
        "分配峰值MiB": peak,
        "实际更新": updates,
        "最后损失": float(loss),
        "同步阶段ms": {name: statistics.median(samples) for name, samples in phases.items()},
    }


if __name__ == "__main__":
    args = parse_args()
    result = json.dumps(run(args), ensure_ascii=False, indent=2)
    args.output.write_text(result + "\n", encoding="utf-8")
    print(result)
