# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from pathlib import Path

from ultralytics.engine.model import Model
from ultralytics.models.detr.model import DETR

from .train import RTDETRTrainer


class RTDETR(DETR):
    """RT-DETR 的显式训练、验证和推理入口。"""

    trainer_class = RTDETRTrainer
    cli_wrapper = "rtdetr"

    def __init__(self, model: str | Path | Model = "rtdetr-l.pt") -> None:
        """使用指定的 RT-DETR 模型或默认的 RT-DETR-L 权重。"""
        super().__init__(model)
