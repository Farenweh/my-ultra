# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from ultralytics.models.detr.val import (
    DETRCOCODataset as RTDETRCOCODataset,
    DETRDataset as RTDETRDataset,
    DETRValidator,
    build_detr_dataset as build_rtdetr_dataset,
)

__all__ = ("RTDETRCOCODataset", "RTDETRDataset", "RTDETRValidator", "build_rtdetr_dataset")


class RTDETRValidator(DETRValidator):
    """RT-DETR 使用通用 DETR 验证流程。"""
