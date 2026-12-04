# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from typing import Any

import torch

from ultralytics.data import COCODetectionDataset, YOLODataset
from ultralytics.data.build import _get_dataset_split
from ultralytics.data.utils import get_split_fraction
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils import colorstr, ops
from ultralytics.utils.checks import check_imgsz


class DETRDataset(YOLODataset):
    """DETR 系列使用方形缩放，默认关闭矩形加载。"""

    def load_image(self, i, rect_mode=False):
        """按指定缩放方式读取单张图片。"""
        return super().load_image(i=i, rect_mode=rect_mode)


class DETRCOCODataset(DETRDataset, COCODetectionDataset):
    """使用 COCO JSON 标注并保持 DETR 方形缩放行为的数据集。"""


def build_detr_dataset(args, img_path: str, batch: int | None, data: dict[str, Any], mode: str):
    """根据当前划分的标注格式构建 DETR 数据集。"""
    split = _get_dataset_split(data, mode, img_path)
    dataset_class = DETRCOCODataset if data.get("annotation_formats", {}).get(split) == "coco_json" else DETRDataset
    kwargs = {
        "img_path": img_path,
        "imgsz": args.imgsz,
        "batch_size": batch,
        "augment": mode == "train",
        "hyp": args,
        "tile": args.tile,
        "rect": False,
        "cache": args.cache or None,
        "single_cls": args.single_cls or False,
        "prefix": colorstr(f"{mode}: "),
        "classes": args.classes,
        "data": data,
        "fraction": 1.0 if data.get("complete") else get_split_fraction(args.fraction, split),
        "metadata_cache": args.metadata_cache,
        "data_verify": args.data_verify,
        "data_retries": args.data_retries,
    }
    if dataset_class is DETRCOCODataset:
        kwargs["json_file"] = data["annotations"][split]
        kwargs["split"] = split
    return dataset_class(**kwargs)


class DETRValidator(DetectionValidator):
    """使用 DETR 数据集，并对解码器返回的 Top-K 检测框做后处理。"""

    def build_dataset(self, img_path, mode="val", batch=None):
        """构建验证数据集。"""
        return build_detr_dataset(self.args, img_path, batch, self.data, mode)

    def postprocess(
        self, preds: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor]
    ) -> list[dict[str, torch.Tensor]]:
        """Apply post-processing to prediction outputs.

        Top-k selection is already performed inside the decoder head. This method converts normalized xywh
        coordinates to pixel xyxy format.

        Args:
            preds (torch.Tensor | list | tuple): Predictions from the model with shape (batch_size, num_queries, 6),
                where the last dimension is [cx, cy, w, h, score, class].

        Returns:
            (list[dict[str, torch.Tensor]]): List of dictionaries for each image, each containing:
                - 'bboxes': Tensor of shape (N, 4) with bounding box coordinates in xyxy pixel format
                - 'conf': Tensor of shape (N,) with confidence scores
                - 'cls': Tensor of shape (N,) with class indices
        """
        if isinstance(preds, (list, tuple)):
            preds = preds[0]

        bboxes, scores, labels = preds.split((4, 1, 1), dim=-1)
        shape = check_imgsz(self.args.imgsz, stride=1, min_dim=2)
        bboxes = ops.xywh2xyxy(bboxes) * bboxes.new_tensor(shape)[[1, 0, 1, 0]]
        scores, labels = scores.squeeze(-1), labels.squeeze(-1)
        if self.args.classes is not None:
            scores = scores.masked_fill(~(labels[..., None] == labels.new_tensor(self.args.classes)).any(-1), 0)
        masks = [(score > self.args.conf).nonzero().squeeze(1)[: self.args.max_det] for score in scores]

        return [
            {"bboxes": bbox[m], "conf": score[m], "cls": label[m]}
            for bbox, score, label, m in zip(bboxes, scores, labels, masks)
        ]
