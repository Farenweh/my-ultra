# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from pathlib import Path

from ultralytics.engine.model import Model
from ultralytics.nn.backends.base import BaseBackend
from ultralytics.nn.tasks import DETRDetectionModel
from ultralytics.utils.torch_utils import TORCH_1_11

from .predict import DETRPredictor
from .train import DETRTrainer


class DETR(Model):
    """由显式选择的训练器提供 DETR 系列模型与验证器。"""

    trainer_class: type[DETRTrainer]

    def __init__(self, model: str | Path | Model) -> None:
        """核对权重或导出模型与当前入口的架构是否一致。"""
        if not TORCH_1_11:
            raise RuntimeError("DETR 系列需要 torch>=1.11。")
        super().__init__(model=model, task="detect")
        expected = self.trainer_class.model_class
        if isinstance(self.model, (str, Path)):
            head = BaseBackend.read_metadata(self.model).get("head")
        else:
            if isinstance(self.model, DETRDetectionModel) and not isinstance(self.model, expected):
                raise ValueError(f"{type(self.model).__name__} 与 {type(self).__name__} 入口不匹配。")
            head = type(self.model.model[-1]).__name__
        if head and head != expected.decoder_type.__name__:
            raise ValueError(f"{type(self).__name__} 需要 {expected.decoder_type.__name__}，实际为 {head}。")

    @property
    def task_map(self) -> dict:
        """同一个入口的构建、训练、验证和预测使用同一套组件。"""
        return {
            "detect": {
                "predictor": DETRPredictor,
                "validator": self.trainer_class.validator_class,
                "trainer": self.trainer_class,
                "model": self.trainer_class.model_class,
            }
        }
