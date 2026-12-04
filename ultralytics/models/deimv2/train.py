# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from ultralytics.models.detr.train import DETRTrainer
from ultralytics.nn.tasks import DEIMv2DetectionModel

from .val import DEIMv2Validator


class DEIMv2Trainer(DETRTrainer):
    """绑定 DEIMv2 模型和验证器。"""

    model_class = DEIMv2DetectionModel
    validator_class = DEIMv2Validator
