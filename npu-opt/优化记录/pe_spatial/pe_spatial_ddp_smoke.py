"""使用torchrun验证两卡冻结PE-Spatial-L骨干网络的检测训练。"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from ultralytics.nn.tasks import DetectionModel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, required=True, help="第 0 层为 PE-Spatial-L 的检测模型 YAML")
    args = parser.parse_args()
    if not args.model_config.is_file():
        parser.error(f"找不到模型配置文件 {args.model_config}")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")
    dist.init_process_group(backend="hccl")
    try:
        model = DetectionModel(args.model_config, ch=3, nc=2, verbose=False, summary=False)
        for parameter in model.model[0].parameters():
            parameter.requires_grad_(False)
        model.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
        model = model.to(device).train()
        model.criterion = model.init_criterion()
        dynamic_cache_names = {"_frequency_cache", "_sin_cache", "_cos_cache", "_pos_embed_cache"}
        assert not dynamic_cache_names & dict(model.named_buffers()).keys()
        ddp = DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=True)
        optimizer = torch.optim.SGD(
            (parameter for parameter in ddp.parameters() if parameter.requires_grad),
            lr=1e-4,
            momentum=0.9,
            foreach=False,
        )
        batch = {
            "batch_idx": torch.tensor([0], device=device, dtype=torch.long),
            "cls": torch.zeros((1, 1), device=device),
            "bboxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]], device=device),
        }
        optimizer.zero_grad(set_to_none=True)
        image = torch.rand(1, 3, 644, 644, device=device)
        with torch.autocast("npu", dtype=torch.float16):
            predictions = ddp(image)
            loss, _ = model.loss(batch, predictions)
            total = loss.sum()
        total.backward()
        optimizer.step()
        reduced = total.detach().clone()
        dist.all_reduce(reduced)
        reduced /= dist.get_world_size()
        assert torch.isfinite(reduced)
        assert all(parameter.grad is None for parameter in model.model[0].parameters())
        if dist.get_rank() == 0:
            print(f"两卡PE-Spatial DDP smoke通过，平均loss={float(reduced):.6f}")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
