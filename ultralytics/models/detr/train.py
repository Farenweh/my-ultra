# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from copy import copy

from ultralytics.engine.trainer import BaseTrainer
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DETRDetectionModel
from ultralytics.utils import RANK
from ultralytics.utils.torch_utils import unwrap_model

from .val import DETRValidator, build_detr_dataset


class DETRTrainer(DetectionTrainer):
    """共用 DETR 的数据处理、编译前向与分布式训练策略。"""

    model_class: type[DETRDetectionModel]
    validator_class: type[DETRValidator]
    get_class_counts = BaseTrainer.get_class_counts  # DETR 损失不使用 YOLO 类别权重。

    def get_model(self, cfg=None, weights=None, verbose=True):
        """按具体训练器声明的模型类型构造网络，再迁移匹配的类别权重。"""
        model = self.set_model_names_for_load(
            self.model_class(
                cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK in {-1, 0}, summary=False
            )
        )
        if weights is not None:
            model.load(weights)
        return model

    def build_dataset(self, img_path, mode="train", batch=None):
        """构建训练或验证数据集。"""
        return build_detr_dataset(self.args, img_path, batch, self.data, mode)

    def _model_forward(self, batch):
        """编译前准备 GT，并通过原有模型包装执行含去噪 query 的前向。"""
        if not self.args.compile:
            return super()._model_forward(batch)
        model = unwrap_model(self.model)
        targets = model._prepare_targets(batch)
        preds = self.model(batch["img"], batch=targets)
        return model.loss(batch, preds, targets=targets)

    def _get_ddp_static_graph(self) -> bool:
        """GT 数量和去噪分支随 batch 变化，不启用静态 DDP 图。"""
        return False

    def _get_ddp_loss_scale(self) -> int:
        """DETR 系列已按匹配目标数归一化，保持各 rank 损失的梯度平均。"""
        return 1

    def get_validator(self):
        """使用与具体检测模型配套的验证器。"""
        return self.validator_class(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks
        )
