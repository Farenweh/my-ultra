# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from ultralytics.models.detr.train import DETRTrainer
from ultralytics.nn.tasks import RTDETRDetectionModel

from .val import RTDETRValidator


class RTDETRTrainer(DETRTrainer):
    """绑定 RTDETR 模型和验证器。"""

    model_class = RTDETRDetectionModel
    validator_class = RTDETRValidator
