# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from ultralytics.models.detr.model import DETR

from .train import DEIMv2Trainer


class DEIMv2(DETR):
    """显式加载 DEIMv2 的 YAML、权重或导出模型。"""

    trainer_class = DEIMv2Trainer
    cli_wrapper = "deimv2"
