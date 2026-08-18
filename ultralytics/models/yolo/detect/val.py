# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import json
import os
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from ultralytics.data import build_dataloader, build_yolo_dataset, converter
from ultralytics.data.utils import get_split_fraction
from ultralytics.engine.validator import BaseValidator
from ultralytics.utils import LOCAL_RANK, LOGGER, RANK, nms, ops
from ultralytics.utils.checks import check_requirements
from ultralytics.utils.metrics import ConfusionMatrix, DetMetrics, _box_intersection, _match_iou, box_iou
from ultralytics.utils.plotting import plot_images
from ultralytics.utils.torch_utils import torch_distributed_zero_first


class DetectionValidator(BaseValidator):
    """A class extending the BaseValidator class for validation based on a detection model.

    This class implements validation functionality specific to object detection tasks, including metrics calculation,
    prediction processing, and visualization of results.

    Attributes:
        is_coco (bool): Whether the dataset is COCO.
        is_lvis (bool): Whether the dataset is LVIS.
        class_map (list[int]): Mapping from model class indices to dataset class indices.
        metrics (DetMetrics): Object detection metrics calculator.
        iouv (torch.Tensor): IoU thresholds for mAP calculation.
        niou (int): Number of IoU thresholds.
        jdict (list[dict[str, Any]]): List for storing JSON detection results.

    Examples:
        >>> from ultralytics.models.yolo.detect import DetectionValidator
        >>> args = dict(model="yolo26n.pt", data="coco8.yaml")
        >>> validator = DetectionValidator(args=args)
        >>> validator()
    """

    def __init__(self, dataloader=None, save_dir=None, args=None, _callbacks: dict | None = None) -> None:
        """Initialize detection validator with necessary variables and settings.

        Args:
            dataloader (torch.utils.data.DataLoader, optional): DataLoader to use for validation.
            save_dir (Path, optional): Directory to save results.
            args (dict[str, Any], optional): Arguments for the validator.
            _callbacks (dict, optional): Dictionary of callback functions.
        """
        super().__init__(dataloader, save_dir, args, _callbacks)
        self.is_coco = False
        self.is_coco_json = False
        self.is_lvis = False
        self.class_map = None
        self._coco_cache = {}
        self.args.task = "detect"
        self.iouv = torch.linspace(0.5, 0.95, 10)  # IoU vector for mAP50-95
        self.niou = self.iouv.numel()
        self.metrics = DetMetrics()

    @staticmethod
    def _check_max_det(args, datasets: dict[str, torch.utils.data.Dataset]) -> None:
        """Validate with 300 detections by default, raised to the dataset's largest object count, and warn if over."""
        if default := args.max_det is None:  # validation fills the limit on nearly every image, unlike predict
            args.max_det = 300
        maxima = {
            split: max(
                (
                    len(label["cls"])
                    for subset in getattr(dataset, "datasets", [dataset])
                    if hasattr(subset, "labels")
                    for label in subset.labels
                    if isinstance(label, dict) and getattr(label.get("cls"), "ndim", 0) > 0
                ),
                default=0,
            )
            for split, dataset in datasets.items()
        }
        observed = max(maxima.values())
        if observed <= args.max_det:
            return

        split_counts = ", ".join(f"{split}={count}" for split, count in maxima.items())
        message = (
            f"Dataset images contain up to {observed} objects ({split_counts}), but max_det={args.max_det}. "
            "This mismatch can cap recall and produce invalid validation metrics."
            " Raising it may increase validation cost but cannot increase model or export capacity, which may cap recall."
        )
        if default:
            args.max_det = observed
            message += f" Setting max_det={observed} to match the observed maximum."
        else:
            message += f" Keeping the user-specified max_det={args.max_det}."
        if RANK in {-1, 0}:
            LOGGER.warning(message)

    def preprocess(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Preprocess batch of images for YOLO validation.

        Args:
            batch (dict[str, Any]): Batch containing images and annotations.

        Returns:
            (dict[str, Any]): Preprocessed batch.
        """
        batch = self.preprocess_targets(batch)
        batch["img"] = batch["img"].to(self.device, non_blocking=self.device.type not in {"cpu", "mps"})
        batch["img"] = batch["img"].to(dtype=self.input_dtype).div_(255)
        return batch

    def init_metrics(self, model: torch.nn.Module) -> None:
        """Initialize evaluation metrics for YOLO detection validation.

        Args:
            model (torch.nn.Module): Model to validate.
        """
        if self.args.save_txt:  # labels are appended per image, drop those a previous run or epoch left in save_dir
            with torch_distributed_zero_first(LOCAL_RANK):
                if LOCAL_RANK in {-1, 0}:
                    for f in (self.save_dir / "labels").glob("*.txt"):
                        f.unlink(missing_ok=True)
        self.label_root = os.path.commonpath([Path(f).absolute().parent for f in self.dataloader.dataset.im_files])
        if not self.training:
            self._check_max_det(self.args, {self.args.split or "val": self.dataloader.dataset})
        val = self.data.get(self.args.split, "")  # validation path
        self.is_coco_json = self.data.get("annotation_formats", {}).get(self.args.split) == "coco_json"
        self.is_coco = self.is_coco_json or (
            isinstance(val, str)
            and "coco" in val
            and (val.endswith((f"{os.sep}val2017.txt", f"{os.sep}test-dev2017.txt")))
        )
        self.is_lvis = isinstance(val, str) and "lvis" in Path(val).parts and not self.is_coco  # is LVIS
        self.class_map = (
            self.data["coco_category_ids"]
            if self.is_coco_json
            else converter.coco80_to_coco91_class()
            if self.is_coco
            else list(range(1, len(model.names) + 1))
        )
        # Run COCO-style JSON evaluation for detection-like tasks at final/standalone validation time.
        self.args.save_json |= self.args.task in {"detect", "segment", "pose"} and not self.training
        self.nc = len(model.names)  # NMS needs the model's class count before single_cls merges predictions
        self.names = {0: "item"} if self.args.single_cls and self.nc > 1 else model.names
        self.end2end = getattr(model, "end2end", False)
        native_model = model.model if getattr(model, "format", None) == "pt" else model
        if self.end2end and hasattr(native_model, "set_head_attr"):
            # Class filtering needs candidates before max_det truncation.
            native_model.set_head_attr(max_det=max(self.args.max_det, 300), agnostic_nms=self.args.agnostic_nms)
        self.seen = 0
        self.jdict = []
        self.is_custom_json = self.args.save_json and self.args.task == "detect" and not (self.is_coco or self.is_lvis)
        self.gdict = getattr(self, "gdict", None) if self.is_custom_json else None
        self.build_gdict = self.is_custom_json and self.gdict is None
        self.eval_ids = None
        if self.is_custom_json:
            from ultralytics.engine.val_runtime import get_distributed_val_context

            context = get_distributed_val_context()
            if context is not None:
                # 动态 sampler 持续追加真实原图索引，必须保留列表引用。
                self.eval_ids = context.claimed_indices
            else:
                self.eval_ids = list(self.dataloader.sampler)
                if self.args.tile:
                    self.eval_ids = list(
                        dict.fromkeys(self.dataloader.dataset.labels[i]["source_index"] for i in self.eval_ids)
                    )
        self.pred_counts = []
        if self.build_gdict:
            self.gdict = {"images": [], "annotations": [], "categories": [{"id": x} for x in self.class_map]}
        self.coco_labels = None
        if (
            self.is_coco
            and not self.is_coco_json
            and Path(val).name == "val2017.txt"
            and self.args.task in {"detect", "segment", "pose"}
            and not self.args.single_cls
            and self._annotation_file.is_file()
        ):
            selected = (
                self.class_map[: self.nc]
                if self.args.classes is None
                else (self.class_map[c] for c in np.atleast_1d(self.args.classes))
            )
            key = self._annotation_file, frozenset(selected)
            if key not in self._coco_cache:
                if self.args.task == "segment" and not check_requirements(
                    "faster-coco-eval>=1.6.7", install=not self.training
                ):
                    LOGGER.warning("COCO mask decoder unavailable. Evaluating boxes and masks with YOLO text labels.")
                else:
                    labels = defaultdict(list)
                    with open(key[0], encoding="utf-8") as f:
                        for a in json.load(f)["annotations"]:
                            if a["category_id"] in key[1]:
                                labels[a["image_id"]].append(a)
                    self._coco_cache = {key: labels}
            self.coco_labels = self._coco_cache.get(key)
        self.metrics.names = self.names
        self.metrics.clear_stats()
        self.metrics.clear_image_metrics()
        self.metrics.area_ap = {}
        self.confusion_matrix = ConfusionMatrix(names=self.names, save_matches=self.args.plots and self.args.visualize)

    def get_desc(self) -> str:
        """Return a formatted string summarizing class metrics of YOLO model."""
        columns = ["Images", "Instances"]
        for name, _, _ in self.metrics._ap_metrics():
            columns.extend((f"{name}(P", "R", "mAP50", "mAP50-95)"))
        return ("%22s" + "%11s" * len(columns)) % ("Class", *columns)

    def postprocess(self, preds: torch.Tensor) -> list[dict[str, torch.Tensor]]:
        """Apply Non-maximum suppression to prediction outputs.

        Args:
            preds (torch.Tensor): Raw predictions from the model.

        Returns:
            (list[dict[str, torch.Tensor]]): Processed predictions after NMS, where each dict contains 'bboxes', 'conf',
                'cls', and 'extra' tensors.
        """
        outputs = nms.non_max_suppression(
            preds,
            self.args.conf,
            self.args.iou,
            classes=None if self.args.single_cls and self.nc == 1 else self.args.classes,
            nc=0 if self.args.task == "detect" else self.nc,
            multi_label=True,
            agnostic=self.args.single_cls or self.args.agnostic_nms,
            max_det=self.args.max_det,
            max_time_img=None,
            end2end=self.end2end,
            rotated=self.args.task == "obb",
        )
        return [{"bboxes": x[:, :4], "conf": x[:, 4], "cls": x[:, 5], "extra": x[:, 6:]} for x in outputs]

    def _prepare_batch(self, batch: dict[str, Any], **targets: torch.Tensor) -> Iterator[dict[str, Any]]:
        """Yield each image's annotations for validation, grouping the batch's target rows once.

        Args:
            batch (dict[str, Any]): Batch data containing images and annotations.
            **targets (torch.Tensor): Per-target tensors in model input pixels that subclasses add or replace, such as
                rotated `bboxes`, `keypoints` or `masks`, with rows in the order of `batch["cls"]`.

        Yields:
            (dict[str, Any]): Prepared annotations of the next image in the batch.
        """
        imgsz = batch["img"].shape[2:]
        if "bboxes" not in targets:
            targets["bboxes"] = ops.xywh2xyxy(batch["bboxes"]) * torch.tensor(imgsz, device=self.device)[[1, 0, 1, 0]]
        counts = torch.bincount(batch["batch_idx"].long(), minlength=len(batch["im_file"])).tolist()  # rows per image
        targets = {k: v.split(counts) for k, v in {"cls": batch["cls"].squeeze(-1), **targets}.items()}
        for si in range(len(counts)):
            yield {
                **{k: v[si] for k, v in targets.items()},
                "ori_shape": batch["ori_shape"][si],
                "imgsz": imgsz,
                "ratio_pad": batch["ratio_pad"][si],
                "im_file": batch["im_file"][si],
                "image_id": batch["image_id"][si] if "image_id" in batch else None,
            }

    def _prepare_pred(self, pred: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Prepare predictions for evaluation against ground truth.

        Args:
            pred (dict[str, torch.Tensor]): Post-processed predictions from the model.

        Returns:
            (dict[str, torch.Tensor]): Predictions with classes set to 0 when `single_cls` is enabled.
        """
        if self.args.single_cls:
            pred["cls"] *= 0
        return pred

    def update_metrics(self, preds: list[dict[str, torch.Tensor]], batch: dict[str, Any]) -> None:
        """Update metrics with new predictions and ground truth.

        Args:
            preds (list[dict[str, torch.Tensor]]): List of predictions from the model.
            batch (dict[str, Any]): Batch data containing ground truth.
        """
        for si, (pred, pbatch) in enumerate(zip(preds, self._prepare_batch(batch))):
            self.seen += 1
            cls = pbatch["cls"].cpu().numpy()
            im_idx = self.eval_ids[self.seen - 1] if self.is_custom_json else None
            if self.build_gdict:
                boxes = ops.xyxy2ltwh(
                    ops.scale_boxes(pbatch["imgsz"], pbatch["bboxes"].clone(), pbatch["ori_shape"], pbatch["ratio_pad"])
                ).tolist()
                self.gdict["images"].append({"id": im_idx})
                self.gdict["annotations"].extend(
                    {
                        "id": (im_idx << 32 | i) + 1,
                        "image_id": im_idx,
                        "category_id": self.class_map[int(c)],
                        "bbox": b,
                        "area": b[2] * b[3],
                        "iscrowd": 0,
                    }
                    for i, (b, c) in enumerate(zip(boxes, cls))
                )
            predn = self._prepare_pred(pred)
            if self.is_custom_json:
                self.pred_counts.append(len(predn["cls"]))

            has_pred = len(predn["cls"]) > 0
            predn_scaled, records = predn, []
            if has_pred and (self.args.save_json or self.args.save_txt or self.coco_labels is not None):
                predn_scaled = self.scale_preds(predn, pbatch)
                if self.args.save_json:
                    first = len(self.jdict)
                    self.pred_to_json(predn_scaled, pbatch)
                    records = self.jdict[first:]
                elif self.coco_labels is not None:
                    records = DetectionValidator._coco_predictions(self, predn_scaled, pbatch)
            if self.coco_labels is not None:
                stat = self._coco_stats(records, predn_scaled, pbatch)
            else:
                stat = {
                    **self._process_batch(predn, pbatch),
                    "target_cls": cls,
                    "conf": predn["conf"].cpu().numpy(),
                    "pred_cls": predn["cls"].cpu().numpy(),
                }
            self.metrics.update_stats(
                {
                    **stat,
                    "target_img": np.unique(stat["target_cls"]),
                    "im_name": Path(pbatch["im_file"]).absolute().relative_to(self.label_root).as_posix(),
                }
            )
            if self.args.plots:
                self.confusion_matrix.process_batch(predn, pbatch, conf=self.args.conf)
                if self.args.visualize:
                    self.confusion_matrix.plot_matches(
                        batch["img"][si],
                        Path(pbatch["im_file"]).absolute().relative_to(self.label_root),
                        self.save_dir,
                        self.args.show_labels,
                        self.args.show_conf,
                    )

            if self.args.save_txt and has_pred:  # flatten the split-relative path to avoid filename collisions
                name = "_".join(Path(pbatch["im_file"]).absolute().relative_to(self.label_root).with_suffix("").parts)
                self.save_one_txt(
                    predn_scaled, self.args.save_conf, pbatch["ori_shape"], self.save_dir / "labels" / f"{name}.txt"
                )

    def finalize_metrics(self) -> None:
        """Set final values for metrics speed and confusion matrix."""
        if self.args.plots:
            self.confusion_matrix.plot(normalize=(True, False), save_dir=self.save_dir, on_plot=self.on_plot)
        self.metrics.speed = self.speed
        self.metrics.confusion_matrix = self.confusion_matrix
        self.metrics.save_dir = self.save_dir

    def _gather_image_metrics(self, metric) -> None:
        """Gather per-image metrics from all GPUs for a single metric object."""
        if RANK == 0:
            gathered_image_metrics = [None] * dist.get_world_size()
            dist.gather_object(metric.image_metrics, gathered_image_metrics, dst=0)
            metric.clear_image_metrics()
            for image_metrics in gathered_image_metrics:
                if image_metrics:
                    metric.image_metrics.update(image_metrics)
        elif RANK > 0:
            dist.gather_object(metric.image_metrics, None, dst=0)
            metric.clear_image_metrics()

    def gather_stats(self) -> None:
        """Gather stats from all GPUs."""
        from ultralytics.engine.val_runtime import get_distributed_val_context

        distributed_val_context = get_distributed_val_context()
        if RANK == 0:
            gathered_stats = [None] * dist.get_world_size()
            stats_payload = (
                (distributed_val_context.claimed_indices, self.metrics.stats)
                if distributed_val_context is not None
                else self.metrics.stats
            )
            dist.gather_object(stats_payload, gathered_stats, dst=0)
            merged_stats = {key: [] for key in self.metrics.stats}
            if distributed_val_context is not None:
                records = []
                for indices, stats_dict in gathered_stats:
                    for offset, sample_index in enumerate(indices):
                        records.append((sample_index, {key: value[offset] for key, value in stats_dict.items()}))
                for _, record in sorted(records, key=lambda item: item[0]):
                    for key, value in record.items():
                        merged_stats.setdefault(key, []).append(value)
            else:
                for stats_dict in gathered_stats:
                    for key, value in stats_dict.items():
                        merged_stats.setdefault(key, []).extend(value)
            gathered_json = [None] * dist.get_world_size()
            dist.gather_object(
                (self.jdict, self.gdict if self.build_gdict else None, self.pred_counts), gathered_json, dst=0
            )
            self.jdict = [x for jdict, _, _ in gathered_json for x in jdict]
            self.pred_counts = [x for _, _, counts in gathered_json for x in counts]
            if self.build_gdict:
                for key in "images", "annotations":
                    self.gdict[key] = [x for _, gdict, _ in gathered_json for x in gdict[key]]
            if distributed_val_context is not None and not self.gdict:
                self.jdict.sort(
                    key=lambda item: (
                        str(item.get("image_id", "")),
                        int(item.get("category_id", -1)),
                        tuple(item.get("bbox", ())),
                    )
                )
            self.metrics.stats = merged_stats
            self.seen = self.num_images
        elif RANK > 0:
            stats_payload = (
                (distributed_val_context.claimed_indices, self.metrics.stats)
                if distributed_val_context is not None
                else self.metrics.stats
            )
            dist.gather_object(stats_payload, None, dst=0)
            dist.gather_object((self.jdict, self.gdict if self.build_gdict else None, self.pred_counts), None, dst=0)
            self.jdict = []
            self.metrics.clear_stats()
        if RANK > -1:
            for _, _, metric in self.metrics._ap_metrics():
                self._gather_image_metrics(metric)
        if self.args.plots and RANK > -1:
            matrix = torch.as_tensor(self.confusion_matrix.matrix, dtype=torch.float32, device=self.device)
            dist.reduce(matrix, dst=0, op=dist.ReduceOp.SUM)
            if RANK == 0:
                self.confusion_matrix.matrix = matrix.cpu().numpy()

    def get_stats(self) -> dict[str, Any]:
        """Calculate and return metrics statistics.

        Returns:
            (dict[str, Any]): Dictionary containing metrics results.
        """
        self.metrics.process(save_dir=self.save_dir, plot=self.args.plots, on_plot=self.on_plot)
        stats = self.metrics.results_dict
        if self.args.save_json and self.args.task == "detect":
            stats.update({f"metrics/mAP_{x}(B)": 0.0 for x in ("small", "medium", "large")})
            if self.training:
                stats = self.eval_json(stats)
        self.metrics.clear_stats()
        return stats

    def print_results(self) -> None:
        """Print training/validation set metrics per class."""
        pf = "%22s" + "%11i" * 2 + "%11.3g" * len(self.metrics.keys)  # print format
        LOGGER.info(pf % ("all", self.seen, self.metrics.nt_per_class.sum(), *self.metrics.mean_results()))
        if self.metrics.nt_per_class.sum() == 0:
            LOGGER.warning(f"no labels found in {self.args.task} set, cannot compute metrics without labels")

        # Print results per class
        if self.args.verbose and not self.training and len(self.names) > 1:
            for i, c in enumerate(self.metrics.ap_class_index):
                LOGGER.info(
                    pf
                    % (
                        self.names[c],
                        self.metrics.nt_per_image[c],
                        self.metrics.nt_per_class[c],
                        *self.metrics.class_result(i),
                    )
                )

    def _process_batch(self, preds: dict[str, torch.Tensor], batch: dict[str, Any]) -> dict[str, np.ndarray]:
        """Return correct prediction matrix.

        Args:
            preds (dict[str, torch.Tensor]): Dictionary containing prediction data with 'bboxes' and 'cls' keys.
            batch (dict[str, Any]): Batch dictionary containing ground truth data with 'bboxes' and 'cls' keys.

        Returns:
            (dict[str, np.ndarray]): Dictionary containing 'tp' key with correct prediction matrix of shape (N, 10) for
                10 IoU levels.
        """
        if batch["cls"].shape[0] == 0 or preds["cls"].shape[0] == 0:
            return {"tp": np.zeros((preds["cls"].shape[0], self.niou), dtype=bool)}
        iou = box_iou(batch["bboxes"], preds["bboxes"])
        return {"tp": self.match_predictions(preds["cls"], batch["cls"], iou).cpu().numpy()}

    def build_dataset(self, img_path: str, mode: str = "val", batch: int | None = None) -> torch.utils.data.Dataset:
        """Build YOLO Dataset.

        Args:
            img_path (str): Path to the folder containing images.
            mode (str): `train` mode or `val` mode, users are able to customize different augmentations for each mode.
            batch (int, optional): Size of batches, this is for `rect`.

        Returns:
            (Dataset): YOLO dataset.
        """
        fraction = get_split_fraction(self.args.fraction, self.args.split or "val")
        return build_yolo_dataset(
            self.args, img_path, batch, self.data, mode=mode, stride=self.stride, fraction=fraction
        )

    def get_dataloader(self, dataset_path: str, batch_size: int) -> torch.utils.data.DataLoader:
        """Construct and return dataloader.

        Args:
            dataset_path (str): Path to the dataset.
            batch_size (int): Size of each batch.

        Returns:
            (torch.utils.data.DataLoader): DataLoader for validation.
        """
        from ultralytics.engine.val_runtime import get_distributed_val_context

        distributed_val_context = get_distributed_val_context()
        zero_first = (
            torch_distributed_zero_first(LOCAL_RANK, global_rank=True)
            if distributed_val_context is not None
            else torch_distributed_zero_first(LOCAL_RANK)
        )
        with zero_first:
            dataset = self.build_dataset(dataset_path, batch=batch_size, mode="val")
        # 单类别验证已经将所有标签映射到类别 0。
        if self.names and len(self.names) < self.data["nc"] and not self.args.single_cls:
            LOGGER.warning(f"Skipping labels of classes the model (nc={len(self.names)}) cannot predict.")
            dataset.update_labels(list(range(len(self.names))))
        return build_dataloader(
            dataset,
            batch_size,
            self.args.workers,
            shuffle=False,
            rank=distributed_val_context.rank if distributed_val_context is not None else -1,
            pin_memory=self.training,
            device=self.device,
            distributed_val_context=distributed_val_context,
        )

    def plot_val_samples(self, batch: dict[str, Any], ni: int) -> None:
        """Plot validation image samples.

        Args:
            batch (dict[str, Any]): Batch containing images and annotations.
            ni (int): Batch index.
        """
        plot_images(
            labels=batch,
            paths=batch["im_file"],
            fname=self.save_dir / f"val_batch{ni}_labels.jpg",
            names=self.names,
            class_colors=self.data.get("colors"),
            on_plot=self.on_plot,
        )

    def plot_predictions(
        self, batch: dict[str, Any], preds: list[dict[str, torch.Tensor]], ni: int, max_det: int | None = None
    ) -> None:
        """Plot predicted bounding boxes on input images and save the result.

        Args:
            batch (dict[str, Any]): Batch containing images and annotations.
            preds (list[dict[str, torch.Tensor]]): List of predictions from the model.
            ni (int): Batch index.
            max_det (int | None): Maximum number of detections to plot per image, defaults to `args.max_det`.
        """
        if not preds:
            return
        for i, pred in enumerate(preds):
            pred["batch_idx"] = torch.ones_like(pred["conf"]) * i  # add batch index to predictions
        keys = preds[0].keys()
        max_det = max_det or self.args.max_det
        batched_preds = {k: torch.cat([x[k][:max_det] for x in preds], dim=0) for k in keys}
        batched_preds["bboxes"] = ops.xyxy2xywh(batched_preds["bboxes"])  # convert to xywh format
        plot_images(
            images=batch["img"],
            labels=batched_preds,
            paths=batch["im_file"],
            fname=self.save_dir / f"val_batch{ni}_pred.jpg",
            names=self.names,
            class_colors=self.data.get("colors"),
            on_plot=self.on_plot,
        )  # pred

    def save_one_txt(self, predn: dict[str, torch.Tensor], save_conf: bool, shape: tuple[int, int], file: Path) -> None:
        """Save YOLO detections to a txt file in normalized coordinates in a specific format.

        Args:
            predn (dict[str, torch.Tensor]): Dictionary containing predictions with keys 'bboxes', 'conf', and 'cls'.
            save_conf (bool): Whether to save confidence scores.
            shape (tuple[int, int]): Shape of the original image (height, width).
            file (Path): File path to save the detections.
        """
        from ultralytics.engine.results import Results

        Results(
            np.zeros((shape[0], shape[1]), dtype=np.uint8),
            path=None,
            names=self.names,
            boxes=torch.cat([predn["bboxes"], predn["conf"].unsqueeze(-1), predn["cls"].unsqueeze(-1)], dim=1),
        ).save_txt(file, save_conf=save_conf)

    def pred_to_json(self, predn: dict[str, torch.Tensor], pbatch: dict[str, Any]) -> None:
        """Serialize YOLO predictions to COCO json format.

        Args:
            predn (dict[str, torch.Tensor]): Predictions dictionary containing 'bboxes', 'conf', and 'cls' keys with
                bounding box coordinates, confidence scores, and class predictions.
            pbatch (dict[str, Any]): Batch dictionary containing 'imgsz', 'ori_shape', 'ratio_pad', and 'im_file'.

        Examples:
            >>> result = {
            ...     "image_id": 42,
            ...     "file_name": "42.jpg",
            ...     "category_id": 18,
            ...     "bbox": [258.15, 41.29, 348.26, 243.78],
            ...     "score": 0.236,
            ... }
        """
        self.jdict.extend(self._coco_predictions(predn, pbatch))

    def _coco_predictions(self, predn, pbatch):
        """Build the original-image detections used by JSON export and official COCO box matching."""
        path = Path(pbatch["im_file"])
        image_id = self._image_id(pbatch.get("image_id"), path)
        boxes = ops.xyxy2xywh(predn["bboxes"])
        boxes[:, :2] -= boxes[:, 2:] / 2  # preserve the exported coordinates used by the reference evaluator
        return [
            {
                "image_id": image_id,
                "file_name": path.name,
                "category_id": self.class_map[int(c)],
                "bbox": [round(x, 3) for x in b],
                "score": round(s, 5),
            }
            for b, s, c in zip(boxes.tolist(), predn["conf"].tolist(), predn["cls"].tolist())
        ]

    def _coco_stats(self, records, predn, batch):
        """Score official annotations in original pixels using the detections and score precision of COCO export."""
        image_id = int(Path(batch["im_file"]).stem)
        labels = self.coco_labels[image_id]
        conf = np.array([r["score"] for r in records])
        pred_cls = predn["cls"].cpu().numpy()
        target_cls = np.array([self.class_map.index(a["category_id"]) for a in labels], dtype=int)
        crowd = np.array([bool(a["iscrowd"]) for a in labels], dtype=bool)
        stat = {
            "image_id": image_id,
            "target_cls": target_cls[~crowd],
            "conf": conf,
            "pred_cls": pred_cls,
        }
        thresholds = np.linspace(0.5, 0.95, self.niou)
        order = np.argsort(-conf, kind="stable")
        outside = np.array([not 0 <= r["bbox"][2] * r["bbox"][3] <= 1e10 for r in records], dtype=bool)
        for _, key, _ in self.metrics._ap_metrics():
            ignore = crowd
            if key == "tp_p":
                ignore = crowd | np.array([a["num_keypoints"] == 0 for a in labels], dtype=bool)
                stat["target_cls_p"] = target_cls[~ignore]
            matches = np.full((len(records), self.niou), -1, dtype=np.int8)
            for c in np.unique(pred_cls):
                idx = order[pred_cls[order] == c][: 20 if key == "tp_p" else 100]
                gt = np.flatnonzero(target_cls == c)[::-1]  # the last target wins equal-overlap ties in COCO
                if gt.size:
                    anns = [labels[i] for i in gt]
                    if key == "tp":
                        g = np.array([a["bbox"] for a in anns], dtype=np.float64)
                        d = np.array([records[i]["bbox"] for i in idx], dtype=np.float64)
                        inter = _box_intersection(ops.ltwh2xyxy(g), ops.ltwh2xyxy(d))
                        iou = self._coco_iou(inter, g[:, 2:].prod(1), d[:, 2:].prod(1), crowd[gt])
                    else:
                        iou = self._coco_task_overlap(anns, predn, idx, crowd[gt], records)
                    matches[idx] = _match_iou(iou, thresholds, ignore[gt], crowd[gt])
                else:
                    matches[idx] = 0
            if outside.any():  # COCO ignores unmatched detections outside its all-area range
                matches[(matches == 0) & outside[:, None]] = -1
            stat[key] = matches
        return stat

    @staticmethod
    def _coco_iou(inter, gt_area, dt_area, crowd):
        """Normalize box or mask intersection by detection area for crowds and union for ordinary targets."""
        area = np.where(crowd[:, None], dt_area, dt_area + gt_area[:, None] - inter)
        return np.divide(inter, area, out=np.zeros_like(inter, dtype=np.float64), where=inter > 0)

    @property
    def _annotation_file(self):
        """Return the reference annotation file for this validation split and task."""
        if self.is_coco_json:
            return Path(self.data["annotations"][self.args.split])
        name = "instances_val2017.json"
        if self.args.task == "pose":
            name = "person_keypoints_val2017.json"
        elif self.is_lvis:
            name = f"lvis_v1_{self.args.split}.json"
        return self.data["path"] / "annotations" / name

    def scale_preds(self, predn: dict[str, torch.Tensor], pbatch: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Scale predictions to the original image size."""
        return {
            **predn,
            "bboxes": ops.scale_boxes(
                pbatch["imgsz"],
                predn["bboxes"].clone(),
                pbatch["ori_shape"],
                ratio_pad=pbatch["ratio_pad"],
            ),
        }

    def eval_json(self, stats: dict[str, Any]) -> dict[str, Any]:
        """Evaluate YOLO output in JSON format and return performance statistics.

        Args:
            stats (dict[str, Any]): Current statistics dictionary.

        Returns:
            (dict[str, Any]): Updated statistics dictionary with COCO/LVIS evaluation results.
        """
        if self.gdict:
            predictions = iter(self.jdict)
            pred_json = [
                {**next(predictions), "image_id": image["id"]}
                for image, count in zip(self.gdict["images"], self.pred_counts)
                for _ in range(count)
            ]
        else:
            pred_json = [dict(x) for x in self.jdict]  # faster-coco-eval adds keys to the records it loads
        suffix = [prefix for prefix, _, _ in self.metrics._ap_metrics()]
        iou_types = [{"Box": "bbox", "Mask": "segm", "Pose": "keypoints"}[name] for name in suffix]
        return self.coco_evaluate(stats, pred_json, self.gdict or self._annotation_file, iou_types, suffix)

    @staticmethod
    def _image_id(image_id: Any, path: str | Path) -> int | str:
        """Return the COCO image id used by predictions and generated annotations."""
        if isinstance(image_id, torch.Tensor):
            image_id = image_id.item()
        elif isinstance(image_id, np.generic):
            image_id = image_id.item()
        if image_id is not None:
            return image_id
        stem = Path(path).stem
        return int(stem) if stem.isnumeric() else stem

    @staticmethod
    def _coco_box(box: np.ndarray, shape: tuple[int, int], bbox_format: str, normalized: bool) -> list[float]:
        """Convert a dataset box to absolute COCO xywh format."""
        h, w = shape
        box = np.asarray(box, dtype=np.float64).reshape(4)
        if bbox_format == "xyxy":
            if normalized:
                box *= np.array([w, h, w, h], dtype=np.float64)
            x1, y1, x2, y2 = box.tolist()
            return [x1, y1, max(x2 - x1, 0.0), max(y2 - y1, 0.0)]
        if normalized:
            box *= np.array([w, h, w, h], dtype=np.float64)
        x, y, bw, bh = box.tolist()
        return [x - bw / 2, y - bh / 2, max(bw, 0.0), max(bh, 0.0)]

    @staticmethod
    def _coco_segment(segment: np.ndarray, shape: tuple[int, int], normalized: bool) -> list[list[float]] | None:
        """Convert a YOLO polygon segment to COCO segmentation format."""
        h, w = shape
        segment = np.asarray(segment, dtype=np.float64).reshape(-1, 2)
        if segment.shape[0] < 3:
            return None
        if normalized:
            segment *= np.array([w, h], dtype=np.float64)
        return [[round(float(x), 3) for x in segment.reshape(-1).tolist()]]

    @staticmethod
    def _coco_keypoints(
        keypoints: np.ndarray, shape: tuple[int, int], normalized: bool
    ) -> tuple[list[float], int] | None:
        """Convert YOLO keypoints to COCO keypoint format."""
        keypoints = np.asarray(keypoints, dtype=np.float64)
        if keypoints.ndim != 2 or keypoints.shape[1] != 3:
            return None
        h, w = shape
        if normalized:
            keypoints[:, 0] *= w
            keypoints[:, 1] *= h
        return [round(float(x), 3) for x in keypoints.reshape(-1).tolist()], int((keypoints[:, 2] > 0).sum())

    def _coco_categories(self) -> list[dict[str, Any]]:
        """Build COCO category metadata from the validator names and class map."""
        categories = []
        for class_index, category_id in enumerate(self.class_map or range(1, self.nc + 1)):
            name = (
                self.names.get(class_index, str(class_index))
                if isinstance(self.names, dict)
                else self.names[class_index]
                if class_index < len(self.names)
                else str(class_index)
            )
            category = {"id": int(category_id), "name": str(name)}
            if self.args.task == "pose" and getattr(self, "kpt_shape", None):
                category["keypoints"] = [f"kpt_{i}" for i in range(self.kpt_shape[0])]
                category["skeleton"] = []
            categories.append(category)
        return categories

    def _iter_label_datasets(self):
        """Yield datasets that expose YOLO label dictionaries."""
        dataset = getattr(self.dataloader, "dataset", None)
        datasets = getattr(dataset, "datasets", None)
        if datasets:
            yield from datasets
        elif dataset is not None:
            yield dataset

    def _write_coco_annotations(
        self, anno_json: Path, iou_types: list[str], suffix: list[str]
    ) -> tuple[Path, list[str], list[str]]:
        """Generate a temporary COCO annotation file from YOLO dataset labels."""
        images, annotations = [], []
        annotation_id = 1
        segment_count = keypoint_count = 0

        for dataset in self._iter_label_datasets():
            for label in getattr(dataset, "labels", []):
                im_file = Path(label["im_file"])
                image_id = self._image_id(label.get("image_id"), im_file)
                h, w = (int(x) for x in label["shape"][:2])
                images.append({"id": image_id, "file_name": im_file.name, "height": h, "width": w})

                cls = np.asarray(label.get("cls", []), dtype=np.int64).reshape(-1)
                bboxes = np.asarray(label.get("bboxes", []), dtype=np.float64).reshape(-1, 4)
                segments = label.get("segments")
                if segments is None:
                    segments = []
                keypoints = label.get("keypoints")
                normalized = bool(label.get("normalized", True))
                bbox_format = label.get("bbox_format", "xywh")

                for i, class_index in enumerate(cls.tolist()):
                    if i >= len(bboxes):
                        continue
                    class_index = 0 if self.args.single_cls else int(class_index)
                    if class_index >= len(self.class_map):
                        continue
                    bbox = self._coco_box(bboxes[i], (h, w), bbox_format, normalized)
                    annotation = {
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": int(self.class_map[class_index]),
                        "bbox": [round(float(x), 3) for x in bbox],
                        "area": round(float(bbox[2] * bbox[3]), 3),
                        "iscrowd": 0,
                    }
                    if "segm" in iou_types and i < len(segments):
                        segmentation = self._coco_segment(segments[i], (h, w), normalized)
                        if segmentation:
                            annotation["segmentation"] = segmentation
                            segment_count += 1
                    if "keypoints" in iou_types and keypoints is not None and i < len(keypoints):
                        kpt = self._coco_keypoints(keypoints[i], (h, w), normalized)
                        if kpt:
                            annotation["keypoints"], annotation["num_keypoints"] = kpt
                            keypoint_count += 1
                    annotations.append(annotation)
                    annotation_id += 1

        data = {"images": images, "annotations": annotations, "categories": self._coco_categories()}
        anno_json = self.save_dir / "coco_eval_annotations.json"
        with open(anno_json, "w", encoding="utf-8") as f:
            json.dump(data, f)
        LOGGER.info(f"Saving generated COCO-style annotations to {anno_json}...")

        available = {"bbox"}
        if "segm" in iou_types and annotations and segment_count == len(annotations):
            available.add("segm")
        elif "segm" in iou_types:
            LOGGER.warning("当前数据集没有完整 polygon segments，COCO-style eval 将只运行 bbox。")
        if "keypoints" in iou_types and annotations and keypoint_count == len(annotations):
            available.add("keypoints")
        elif "keypoints" in iou_types:
            LOGGER.warning("当前数据集没有完整 COCO keypoints 标注，COCO-style eval 将只运行 bbox。")

        filtered = [(iou_type, suffix[i]) for i, iou_type in enumerate(iou_types) if iou_type in available]
        return anno_json, [x[0] for x in filtered], [x[1] for x in filtered]

    def _resolve_coco_annotations(
        self, anno_json: str | Path, iou_types: list[str], suffix: list[str]
    ) -> tuple[Path, list[str], list[str]]:
        """Return an existing or generated COCO annotation file and matching eval types."""
        anno_json = Path(anno_json)
        if anno_json.is_file():
            return anno_json, iou_types, suffix
        return self._write_coco_annotations(anno_json, iou_types, suffix)

    def _coco_image_ids(self, anno_json: Path) -> list[int | str]:
        """Return image ids to evaluate."""
        image_ids = []
        for dataset in self._iter_label_datasets():
            dataset_image_ids = []
            for label in getattr(dataset, "labels", []):
                if label.get("im_file"):
                    dataset_image_ids.append(self._image_id(label.get("image_id"), label["im_file"]))
            if not dataset_image_ids:
                dataset_image_ids.extend(self._image_id(None, im_file) for im_file in getattr(dataset, "im_files", []))
            image_ids.extend(dataset_image_ids)
        if image_ids:
            return image_ids
        with open(anno_json, encoding="utf-8") as f:
            data = json.load(f)
        return [x["id"] for x in data.get("images", [])]

    @staticmethod
    def _coco_image_id_key(image_id: Any) -> tuple[str, int | str]:
        """为支持的 COCO image id 生成类型安全的映射键。"""
        if type(image_id) not in {int, str}:
            raise TypeError(f"COCO image_id 必须是整数或字符串，实际为 {type(image_id).__name__}: {image_id!r}")
        return type(image_id).__name__, image_id

    def _prepare_coco_eval_inputs(
        self, pred_json: Path | list[dict[str, Any]], anno_json: Path
    ) -> tuple[
        dict[str, Any],
        Path | list[dict[str, Any]],
        dict[tuple[str, int | str], int],
        Path | None,
    ]:
        """在内存中将非整数 COCO image id 稳定映射为评估器支持的整数。"""
        with open(anno_json, encoding="utf-8") as f:
            annotations = json.load(f)
        images = annotations.get("images", [])
        if all(type(image.get("id")) is int for image in images):
            return annotations, pred_json, {}, None

        image_id_map = {}
        mapping_records = []
        for evaluation_image_id, image in enumerate(images, 1):
            source_image_id = image.get("id")
            key = self._coco_image_id_key(source_image_id)
            if key in image_id_map:
                raise ValueError(f"COCO annotations.images 存在重复 image_id: {source_image_id!r}")
            image_id_map[key] = evaluation_image_id
            mapping_records.append({"evaluation_image_id": evaluation_image_id, "source_image_id": source_image_id})
            image["id"] = evaluation_image_id

        def remap(items: list[dict[str, Any]], source: str) -> None:
            for item in items:
                source_image_id = item.get("image_id")
                key = self._coco_image_id_key(source_image_id)
                if key not in image_id_map:
                    raise ValueError(f"{source} 引用了 annotations.images 中不存在的 image_id: {source_image_id!r}")
                item["image_id"] = image_id_map[key]

        remap(annotations.get("annotations", []), "COCO annotations")
        if isinstance(pred_json, (str, Path)):
            with open(pred_json, encoding="utf-8") as f:
                predictions = json.load(f)
        else:
            predictions = [dict(prediction) for prediction in pred_json]
        if not isinstance(predictions, list):
            raise TypeError(f"COCO predictions 顶层必须是列表，实际为 {type(predictions).__name__}")
        remap(predictions, "COCO predictions")

        mapping_file = self.save_dir / "coco_eval_image_id_map.json"
        mapping_file.write_text(
            json.dumps(
                {
                    "annotations": str(anno_json),
                    "predictions": str(pred_json),
                    "images": mapping_records,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        LOGGER.info(
            f"faster-coco-eval 不支持非整数 image_id，已在内存中稳定映射 {len(image_id_map)} 张图片；"
            f"映射见 {mapping_file}"
        )
        return annotations, predictions, image_id_map, mapping_file

    def coco_evaluate(
        self,
        stats: dict[str, Any],
        pred_json: str | Path | list,
        anno_json: str | Path | dict,
        iou_types: str | list[str] = "bbox",
        suffix: str | list[str] = "Box",
    ) -> dict[str, Any]:
        """Evaluate COCO/LVIS or custom COCO-format detection metrics using faster-coco-eval.

        Args:
            stats (dict[str, Any]): Dictionary to store computed metrics and statistics.
            pred_json (str | Path | list): Path or in-memory predictions in COCO format.
            anno_json (str | Path | dict): Path or in-memory ground truth in COCO format.
            iou_types (str | list[str]): IoU types to evaluate, such as "bbox", "segm", or "keypoints".
            suffix (str | list[str]): Metric suffixes corresponding to the IoU types.

        Returns:
            (dict[str, Any]): Updated stats dictionary containing the computed COCO-format evaluation metrics.
        """
        gdict = getattr(self, "gdict", None)
        # 原始 COCO/LVIS 标注保留多类别，因此单类别验证需要生成相应标注。
        if self.args.save_json and self.jdict and (gdict or not (self.args.single_cls and (self.is_coco or self.is_lvis))):
            LOGGER.info("\nEvaluating faster-coco-eval mAP...")
            try:
                iou_types = [iou_types] if isinstance(iou_types, str) else iou_types
                suffix = [suffix] if isinstance(suffix, str) else suffix
                if not gdict:
                    anno_json, iou_types, suffix = self._resolve_coco_annotations(anno_json, iou_types, suffix)
                    for path in (pred_json, anno_json):
                        if isinstance(path, (str, Path)):
                            assert Path(path).is_file(), f"{path} file not found"
                if not iou_types:
                    LOGGER.warning("没有可用于 faster-coco-eval 的 COCO-style eval 类型。")
                    return stats
                check_requirements("faster-coco-eval>=1.6.7")
                from faster_coco_eval import COCO, COCOeval_faster

                if gdict:
                    anno = getattr(self, "_coco_api", None) or COCO(anno_json)
                    self._coco_api = anno
                    pred = anno.loadRes(pred_json)
                    image_ids = anno.getImgIds()
                    summary_lines = ["predictions: in-memory", "annotations: in-memory"]
                else:
                    image_ids = self._coco_image_ids(anno_json)
                    anno_input, pred_input, image_id_map, mapping_file = self._prepare_coco_eval_inputs(
                        pred_json, anno_json
                    )
                    if image_id_map:
                        image_ids = [image_id_map[self._coco_image_id_key(image_id)] for image_id in image_ids]
                    anno = getattr(self, "_coco_api", None) or COCO(anno_input)
                    self._coco_api = anno
                    pred = anno.loadRes(pred_input)
                    summary_lines = [f"predictions: {pred_json}", f"annotations: {anno_json}"]
                    if mapping_file:
                        summary_lines.append(f"image_id_map: {mapping_file}")
                for i, iou_type in enumerate(iou_types):
                    summary_lines.extend(("", f"iou_type: {iou_type}"))

                    def print_summary(*values):
                        message = " ".join(str(x) for x in values)
                        summary_lines.append(str(message))
                        LOGGER.info(message)

                    val = COCOeval_faster(
                        anno, pred, iouType=iou_type, lvis_style=self.is_lvis, print_function=print_summary
                    )
                    val.params.imgIds = image_ids
                    if not gdict and self.args.classes is not None:
                        val.params.catIds = [self.class_map[c] for c in np.atleast_1d(self.args.classes)]
                    val.evaluate()
                    val.accumulate()
                    val.summarize()

                    if not self.training:
                        stats[f"metrics/mAP50({suffix[i][0]})"] = val.stats_as_dict["AP_50"]
                        stats[f"metrics/mAP50-95({suffix[i][0]})"] = val.stats_as_dict["AP_all"]
                        stats["fitness"] = 0.9 * val.stats_as_dict["AP_all"] + 0.1 * val.stats_as_dict["AP_50"]
                    for x in "small", "medium", "large":
                        if f"AP_{x}" in val.stats_as_dict:  # COCO keypoint evaluation has no small area range
                            key = f"metrics/mAP_{x}({suffix[i][0]})"
                            stats[key] = self.metrics.area_ap[key] = val.stats_as_dict[f"AP_{x}"]
                    if not self.training and self.is_lvis:
                        stats[f"metrics/APr({suffix[i][0]})"] = val.stats_as_dict["APr"]
                        stats[f"metrics/APc({suffix[i][0]})"] = val.stats_as_dict["APc"]
                        stats[f"metrics/APf({suffix[i][0]})"] = val.stats_as_dict["APf"]

                if self.is_lvis:
                    stats["fitness"] = stats["metrics/mAP50-95(B)"]  # always use box mAP50-95 for fitness
                summary_file = self.save_dir / "coco_eval.txt"
                summary_file.write_text("\n".join(summary_lines).rstrip() + "\n", encoding="utf-8")
                LOGGER.info(f"Saving COCO-style eval summary to {summary_file}...")
            except Exception as e:
                LOGGER.warning(f"faster-coco-eval unable to run: {e}")
        return stats
