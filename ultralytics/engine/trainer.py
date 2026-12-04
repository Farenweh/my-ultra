# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""
Train a model on a dataset.

Usage:
    $ yolo train model=yolo26n.pt data=coco8.yaml imgsz=640 epochs=100 batch=16
"""

from __future__ import annotations

import gc
import io
import math
import os
import shutil
import subprocess
import threading
import time
import warnings
from contextlib import contextmanager, nullcontext, redirect_stdout
from copy import copy, deepcopy
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist
from torch import nn, optim

from ultralytics import __version__
from ultralytics.cfg import _YOLO_CLI_COMMAND, get_cfg, get_save_dir
from ultralytics.data.utils import check_cls_dataset, check_det_dataset, convert_ndjson_to_yolo_if_needed
from ultralytics.engine.runtime import CallbackHost, ProgressLossReadback, initialize_distributed_runtime
from ultralytics.nn.distill_model import DistillationModel
from ultralytics.nn.tasks import DETRDetectionModel, load_checkpoint
from ultralytics.optim import MuSGD
from ultralytics.utils import (
    DEFAULT_CFG,
    GIT,
    LOCAL_RANK,
    LOGGER,
    RANK,
    TQDM,
    WINDOWS,
    YAML,
    callbacks,
    clean_url,
    colorstr,
    emojis,
)
from ultralytics.utils.autobatch import check_train_batch_size
from ultralytics.utils.checks import (
    EMPTY_VRAM_CACHE,
    IS_ASCEND,
    PROFILE,
    VRAM_TARGET,
    VRAM_TARGET_ENV,
    check_amp,
    check_file,
    check_imgsz,
    check_model_file_from_stem,
    get_ascend_jit_compile,
    print_args,
)

if IS_ASCEND:
    from ultralytics.utils.checks import (
        USE_ASCEND_DDP_BUFFER_ALIGN,
        USE_ASCEND_FUSED_GRAD_CLIP,
        USE_ASCEND_FUSED_OPTIMIZER,
        USE_ASCEND_JIT_COMPILE as USE_ASCEND_JIT_COMPILE,  # 兼容导入时读取配置的调用方
    )

from ultralytics.utils.dist import (
    ddp_cleanup,
    generate_ddp_command,
    generate_k8s_ddp_command,
    is_k8s_distributed_parent,
    is_k8s_training_enabled,
    normalize_k8s_launch_config,
    run_ddp_command,
)
from ultralytics.utils.files import get_latest_run
from ultralytics.utils.patches import override_configs
from ultralytics.utils.plotting import _read_results_csv, plot_results
from ultralytics.utils.torch_utils import (
    TORCH_1_11,
    TORCH_2_0,
    TORCH_2_4,
    TORCH_2_5,
    TORCH_2_13,
    EarlyStopping,
    ModelEMA,
    attempt_compile,
    autocast,
    convert_optimizer_state_dict_to_fp16,
    get_torch_device_backend,
    init_seeds,
    one_cycle,
    parse_device,
    prepare_qat,
    qat_state,
    restore_qat,
    resolve_amp_dtype,
    select_device,
    strip_optimizer,
    strip_qat,
    torch_distributed_zero_first,
    unset_deterministic,
    unwrap_model,
)


class BaseTrainer(CallbackHost):
    """A base class for creating trainers.

    This class provides the foundation for training YOLO models, handling the training loop, validation, checkpointing,
    and various training utilities. It supports both single-GPU and multi-GPU distributed training.

    Attributes:
        args (SimpleNamespace): Configuration for the trainer.
        validator (BaseValidator): Validator instance.
        model (nn.Module): Model instance.
        callbacks (defaultdict): Dictionary of callbacks.
        save_dir (Path): Directory to save results.
        wdir (Path): Directory to save weights.
        last (Path): Path to the last checkpoint.
        best (Path): Path to the best checkpoint.
        save_period (int): Save checkpoint every x epochs (disabled if < 1).
        batch_size (int): Batch size for training.
        epochs (int): Number of epochs to train for.
        start_epoch (int): Starting epoch for training.
        device (torch.device): Device to use for training.
        world_size (int): Number of devices used for training (0 for CPU/MPS).
        amp (bool): Whether Automatic Mixed Precision is enabled.
        scaler (torch.amp.GradScaler): Gradient scaler for AMP.
        data (dict): Dataset dictionary containing paths and metadata.
        ema (ModelEMA): EMA (Exponential Moving Average) of the model.
        resume (bool): Resume training from a checkpoint.
        lf (Callable): Learning rate scheduling function.
        optimizer (torch.optim.Optimizer): Optimizer for training.
        scheduler (torch.optim.lr_scheduler._LRScheduler): Learning rate scheduler.
        best_fitness (float): The best fitness value achieved.
        fitness (float): Current fitness value.
        loss (torch.Tensor): Current loss value.
        tloss (dict): Running mean of loss items.
        loss_names (tuple): Names of loss items, derived from the loss dict returned by the criterion on the first
            batch.
        csv (Path): Path to results CSV file.
        metrics (dict): Dictionary of metrics.
        plots (dict): Dictionary of plots.

    Methods:
        train: Execute the training process.
        validate: Run validation on the val set.
        save_model: Save model training checkpoints.
        get_dataset: Get train and validation datasets.
        setup_model: Load, create, or download model.
        build_optimizer: Construct an optimizer for the model.

    Examples:
        Initialize a task trainer (a BaseTrainer subclass) and start training
        >>> from ultralytics.models.yolo.detect import DetectionTrainer
        >>> trainer = DetectionTrainer(overrides={"model": "yolo26n.pt", "data": "coco8.yaml", "epochs": 1})
        >>> trainer.train()
    """

    _DDP_BUFFER_ALIGN_PREFIX = "_ultralytics_ddp_buffer_align_pad_"

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks: dict | None = None):
        """Initialize the BaseTrainer class.

        Args:
            cfg (str | dict | SimpleNamespace, optional): Path to a configuration file or configuration object.
            overrides (dict, optional): Configuration overrides.
            _callbacks (dict, optional): Dictionary of callback functions.
        """
        self.args = get_cfg(cfg, overrides)
        source_data = vars(self.args).pop("_ddp_source_data", None)
        self.raw_device = self.args.device
        self.k8s_training = is_k8s_training_enabled()
        self.k8s_distributed = self.k8s_training and is_k8s_distributed_parent()
        if self.k8s_distributed and self._device_is_user_set(self.raw_device):
            raise ValueError("在任务提交分布式状态下不应手动设置此值")
        self.check_resume(overrides or {})
        self.source_data = source_data or self.args.data  # keep the run source when get_dataset resolves args.data
        if getattr(self.args, "augmentations", None) and not isinstance(self.args.augmentations[0], dict):
            import albumentations as A

            if any(isinstance(t, A.Lambda) for t in self.args.augmentations):  # to_dict() can't store user functions
                raise TypeError(
                    "A.Lambda augmentations can't be saved in checkpoints. Subclass A.ImageOnlyTransform or "
                    "A.DualTransform in an importable module instead."
                )
            self.args.augmentations = [A.to_dict(t) for t in self.args.augmentations]  # YAML/pickle-safe, DDP-safe
        if self.k8s_distributed:
            self.args.device = self._resolve_k8s_device()
        device_request = self.args.device
        parsed_device = parse_device(device_request)  # 只解析一次 '-1' 自动选择
        explicit_cuda = str(device_request).lower().startswith("cuda")
        self.args.device = (f"cuda:{parsed_device}" if parsed_device else "cuda") if explicit_cuda else parsed_device
        # 无编号的 torch.device('cuda') 表示当前 CUDA 设备，未必是 cuda:0。
        selected_request = (
            device_request
            if isinstance(device_request, torch.device) and device_request.type == "cuda" and device_request.index is None
            else self.args.device
        )
        self.device = select_device(selected_request)
        self.accelerator = get_torch_device_backend(self.device) if self.device.type not in {"cpu", "mps"} else None
        self.validator = None
        self.metrics = None
        self.plots = {}
        init_seeds(self.args.seed + 1 + RANK, deterministic=self.args.deterministic)

        # Dirs
        save_dir_args = self.args
        if self.k8s_training and not getattr(self.args, "save_dir", None):
            # Keep the original args unchanged while preventing per-node path increments.
            save_dir_args = copy(self.args)
            save_dir_args.exist_ok = True
        self.save_dir = get_save_dir(save_dir_args)
        self.args.name = self.save_dir.name  # update name for loggers
        self.wdir = self.save_dir / "weights"  # weights dir
        if RANK in {-1, 0}:
            self.wdir.mkdir(parents=True, exist_ok=True)  # make dir
            self.args.save_dir = str(self.save_dir)
            YAML.save(self.save_dir / "args.yaml", vars(self.args))  # save run args
        self.last, self.best = self.wdir / "last.pt", self.wdir / "best.pt"  # checkpoint paths
        self._saved_checkpoints = set()
        self._training_result = None
        self.save_period = self.args.save_period

        self.batch_size = self.args.batch
        self.epochs = self.args.epochs
        self.start_epoch = 0
        if RANK == -1:
            print_args(vars(self.args))

        # Device
        if self.device.type in {"cpu", "mps"}:
            self.args.workers = 0  # faster CPU training as time dominated by inference, not dataloading

        # Callbacks - initialize early so on_pretrain_routine_start can capture original args.data
        self.setup_callbacks(copy(_callbacks) if _callbacks else callbacks.get_default_callbacks())
        for k, v in self.callbacks.items():
            self.callbacks[k] = v.copy()

        self.local_world_size = self._get_local_world_size(self.args.device)
        self.k8s_launch_config = normalize_k8s_launch_config(self.local_world_size) if self.k8s_distributed else None
        self.nnodes = self.k8s_launch_config.nnodes if self.k8s_launch_config else 1
        env_world_size = int(os.getenv("WORLD_SIZE", 0))
        if LOCAL_RANK != -1 and env_world_size > 0:
            world_size = env_world_size
        elif self.k8s_launch_config:
            world_size = self.local_world_size * self.nnodes
        else:
            world_size = self.local_world_size

        self.ddp = world_size > 1 and LOCAL_RANK == -1
        self.world_size = world_size
        # Run on_pretrain_routine_start before get_dataset() to capture original args.data (e.g., ul:// URIs)
        if RANK in {-1, 0} and not self.ddp:
            self.add_integration_callbacks()
            self.run_callbacks("on_pretrain_routine_start")

        # Model and Dataset
        self.model = check_model_file_from_stem(self.args.model)  # add suffix, i.e. yolo26n -> yolo26n.pt
        with torch_distributed_zero_first(LOCAL_RANK):  # avoid auto-downloading dataset multiple times
            self.data = self.get_dataset()

        self.ema = None

        # Optimization utils init
        self.lf = None
        self.optimizer = None
        self.scheduler = None

        # Epoch level metrics
        self.best_fitness = None
        self.fitness = None
        self.loss = None
        self.tloss = None
        self.loss_names = ()
        self.csv = self.save_dir / "results.csv"
        if self.csv.exists() and not self.args.resume:
            self.csv.unlink()
        self.plot_idx = [0, 1, 2]
        self.nan_recovery_attempts = 0
        self.iters_per_epoch = self.args.iters_per_epoch
        self.global_step = 0
        self.data_cycle = 0
        self._data_cycle_batch = 0
        self._train_cycle_iterator = None
        self._train_cycle_size = None
        self._plot_thread = None
        self._plot_pending = False
        self._plot_lock = threading.Lock()
        self._vram_target_reserve = None
        self._vram_target_applied = False

    @staticmethod
    def _get_local_world_size(device) -> int:
        """Return the number of processes that should run on the local node for the given device spec."""
        if isinstance(device, str) and len(device):
            if device in {"cpu", "mps"}:
                return 0
            return len([x for x in device.split(",") if x.strip()])
        if isinstance(device, (tuple, list)):
            return len(device)
        if isinstance(device, int):
            return 1
        accelerator_available = torch.cuda.is_available() or (IS_ASCEND and torch.npu.is_available())
        return 1 if accelerator_available else 0

    @staticmethod
    def _device_is_user_set(device) -> bool:
        """Return True when the user explicitly provided any non-empty device setting."""
        if device is None:
            return False
        if isinstance(device, str):
            return device.strip().lower() not in {"", "none"}
        if isinstance(device, (tuple, list)):
            return len(device) > 0
        return True

    @staticmethod
    def _resolve_k8s_device() -> str:
        """Resolve all visible local accelerators into an explicit device list for K8s launches."""
        device_count = 0
        if IS_ASCEND and hasattr(torch, "npu") and torch.npu.is_available():
            device_count = torch.npu.device_count()
        elif torch.cuda.is_available():
            device_count = torch.cuda.device_count()
        if device_count < 1:
            raise ValueError("任务提交分布式状态下未检测到可用加速卡。")
        return ",".join(str(i) for i in range(device_count))

    def train(self):
        """Execute the training process, using DDP subprocess for multi-GPU or direct training for single-GPU."""
        # Run subprocess if DDP training, else train normally
        completed = False
        try:
            self._validate_distributed_batch_size()
            if self.ddp:
                # Argument checks
                if self.args.rect:
                    LOGGER.warning("'rect=True' is incompatible with Multi-GPU training, setting 'rect=False'")
                    self.args.rect = False

                cmd, file = None, None
                try:
                    if self.k8s_launch_config:
                        cmd, file = generate_k8s_ddp_command(self)
                    else:
                        cmd, file = generate_ddp_command(self)
                    LOGGER.info(f"{colorstr('DDP:')} debug command {' '.join(cmd)}")
                    run_ddp_command(cmd, file)
                    if RANK in {-1, 0}:
                        self._training_result = self._load_training_result(Path(file).with_suffix(".result.pt"))
                finally:
                    if file is not None:
                        ddp_cleanup(self, str(file))

            else:
                self._do_train()
                completed = True
        finally:
            unset_deterministic()  # never leave deterministic state on, including the DDP parent and failed runs
            if not self.ddp:
                try:
                    self.run_callbacks("teardown")
                finally:
                    self._teardown_train_resources(completed=completed)

    def _validate_distributed_batch_size(self):
        """确保全局 batch 可以平均分给全部分布式进程。"""
        if self.world_size > 1 and (
            isinstance(self.batch_size, bool)
            or not isinstance(self.batch_size, int)
            or self.batch_size < self.world_size
            or self.batch_size % self.world_size
        ):
            raise ValueError(
                f"分布式训练 batch={self.batch_size!r} 必须是不小于 WORLD_SIZE={self.world_size} 的整数倍。"
            )

    def _setup_scheduler(self):
        """Initialize training learning rate scheduler."""
        if self.args.cos_lr:
            self.lf = one_cycle(1, self.args.lrf, self.epochs)  # cosine 1->hyp['lrf']
        else:
            self.lf = lambda x: max(1 - x / self.epochs, 0) * (1.0 - self.args.lrf) + self.args.lrf  # linear
        self.scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=self.lf)

    def _get_warmup_iterations(self, num_batches):
        """Return warmup iterations, leaving at least the final epoch for regular training."""
        warmup_epochs = min(self.args.warmup_epochs, max(self.epochs - 1, 0))
        return round(warmup_epochs * num_batches) if warmup_epochs > 0 else 0

    def _setup_ddp(self):
        """Initialize and set the DistributedDataParallel parameters for training."""
        self.device, self.accelerator, _ = initialize_distributed_runtime(
            device_type=self.device.type,
            device_spec=self.args.device,
            local_rank=LOCAL_RANK,
            rank=RANK,
            world_size=self.world_size,
            dist_module=dist,
            accelerator_resolver=get_torch_device_backend,
        )

    @staticmethod
    def _resolve_ddp_find_unused_parameters(model: nn.Module) -> bool:
        """解析 DDP 是否查找未使用参数。"""
        override = os.getenv("ULTRALYTICS_DDP_FIND_UNUSED_PARAMETERS")
        if override is not None:
            return override == "1"
        return not isinstance(model, DETRDetectionModel)

    @staticmethod
    def _resolve_ddp_gradient_as_bucket_view() -> bool:
        """解析 DDP 梯度是否可以复用通信 bucket view。"""
        return not (IS_ASCEND and USE_ASCEND_FUSED_OPTIMIZER is not False)

    @staticmethod
    def _align_ddp_broadcast_buffers(
        model: nn.Module, world_size: int, alignment_bytes: int = 512
    ) -> dict[tuple[torch.device, torch.dtype], int]:
        """为 DDP buffer broadcast 注册非持久化 padding，保证每链路传输按字节对齐。"""
        prefix = BaseTrainer._DDP_BUFFER_ALIGN_PREFIX
        for name in [name for name in model._buffers if name.startswith(prefix)]:
            del model._buffers[name]

        if not (IS_ASCEND and USE_ASCEND_DDP_BUFFER_ALIGN is not False and world_size > 1 and alignment_bytes > 0):
            return {}

        target_bytes = alignment_bytes * world_size
        grouped_bytes: dict[tuple[torch.device, torch.dtype], int] = {}
        examples: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
        for name, buffer in model.named_buffers():
            if name.startswith(prefix) or buffer is None or buffer.numel() == 0:
                continue
            key = (buffer.device, buffer.dtype)
            grouped_bytes[key] = grouped_bytes.get(key, 0) + buffer.numel() * buffer.element_size()
            examples.setdefault(key, buffer)

        padding: dict[tuple[torch.device, torch.dtype], int] = {}
        for index, (key, total_bytes) in enumerate(
            sorted(grouped_bytes.items(), key=lambda item: (str(item[0][0]), str(item[0][1])))
        ):
            pad_bytes = (-total_bytes) % target_bytes
            if pad_bytes == 0:
                continue
            example = examples[key]
            element_size = example.element_size()
            if pad_bytes % element_size:
                pad_bytes += element_size - pad_bytes % element_size
            pad_elements = pad_bytes // element_size
            model.register_buffer(
                f"{prefix}{index}",
                torch.zeros(pad_elements, dtype=example.dtype, device=example.device),
                persistent=False,
            )
            padding[key] = pad_bytes
        return padding

    def _wrap_ddp(self):
        """用训练任务的 DDP 配置包装当前模型。"""
        if self.world_size <= 1:
            return
        # 编译时按任务选择静态图，以支持一次前向中重复使用参数的损失分支。
        compiled = bool(self.args.compile)
        ddp_kwargs = {"static_graph": self._get_ddp_static_graph()} if TORCH_1_11 else {}
        ddp_kwargs["forward_sync_buffers" if TORCH_2_13 else "broadcast_buffers"] = False
        bucket_view = self._resolve_ddp_gradient_as_bucket_view()
        if TORCH_2_13 and self.device.type == "npu" and not compiled and not bucket_view:
            from ultralytics.engine.npu_format import supports_batched_grad_copy

            # 独立梯度在桶就绪时批量复制和缩放，融合优化器可以继续持有原梯度存储。
            ddp_kwargs["batched_grad_copy"] = (
                os.getenv("USE_ASCEND_DDP_BATCHED_GRAD_COPY", "1") == "1" and supports_batched_grad_copy(self.device)
            )
        padding = self._align_ddp_broadcast_buffers(self.model, self.world_size)
        if padding and RANK in {-1, 0}:
            LOGGER.info(
                "DDP 广播缓冲区对齐填充："
                + ", ".join(f"{device}/{dtype}: {pad_bytes}B" for (device, dtype), pad_bytes in padding.items())
            )
        self.model = nn.parallel.DistributedDataParallel(
            self.model,
            device_ids=[self.device.index],
            find_unused_parameters=False if compiled else self._resolve_ddp_find_unused_parameters(self.model),
            # Ascend 融合优化器会改写 p.grad data pointer，不能接收 DDP bucket view 梯度。
            gradient_as_bucket_view=bucket_view,
            **ddp_kwargs,
        )

    @contextmanager
    def _gradient_sync_context(self, do_step: bool):
        """按梯度累积策略运行微步，NPU 上在模型参数接受梯度前核对异步匹配。"""
        sync = self.model.no_sync() if self.world_size > 1 and not self.args.compile and not do_step else nullcontext()
        checks = nullcontext()
        if self.device.type == "npu":
            from ultralytics.models.utils.npu_matching import checked_training_step

            checks = checked_training_step()
        with sync, checks:
            yield

    def _resolve_val_batch_size(self, train_batch_size: int) -> int:
        """解析训练期间验证 dataloader 的 batch size。"""
        factor = getattr(self.args, "val_batch_factor", None)
        if factor is None:
            # OBB/semantic/depth 的验证样本显存波动更大，默认保持原有 1 倍行为。
            return train_batch_size if self.args.task in {"obb", "semantic", "depth"} else train_batch_size * 2
        if self.args.task in {"obb", "semantic", "depth"} and factor > 1:
            LOGGER.warning(f"task={self.args.task} 时设置 val_batch_factor={factor} 可能增加验证阶段显存占用。")
        return train_batch_size * factor

    def _build_train_pipeline(self):
        """Build dataloaders and update optimizer settings for the current batch size."""
        self._validate_distributed_batch_size()
        batch_size = self.batch_size // max(self.world_size, 1)
        dataloader_rank = RANK if self.world_size > 1 else -1
        self.train_loader = self.get_dataloader(
            self.data["train"], batch_size=batch_size, rank=dataloader_rank, mode="train"
        )
        final_batch_size = len(self.train_loader.sampler) % self.train_loader.batch_size or self.train_loader.batch_size
        min_imgsz = max(self.stride, int(self.args.imgsz * (1 - self.args.multi_scale))) // self.stride * self.stride
        if min_imgsz < 2 * self.stride and not self.train_loader.drop_last and final_batch_size == 1:
            raise ValueError(
                f"final batch=1 training at imgsz={min_imgsz} gives BatchNorm a single value per channel; "
                f"change batch, or use imgsz and multi_scale that keep every size >= {2 * self.stride}"
            )
        val_batch_size = self._resolve_val_batch_size(batch_size)
        self.test_loader = self.get_dataloader(
            self.data[self.args.split],
            batch_size=val_batch_size,
            rank=dataloader_rank,
            mode="val",
        )
        self._train_cycle_size = len(self.train_loader)
        self.iters_per_epoch = self.args.iters_per_epoch or self._train_cycle_size
        self._restore_train_cycle_state(self.global_step, self.data_cycle, self._data_cycle_batch)
        self.accumulate = max(round(self.args.nbs / self.batch_size), 1)  # accumulate loss before optimizing
        weight_decay = self.args.weight_decay * self.batch_size * self.accumulate / self.args.nbs  # scale weight_decay
        if not self.args.time:  # time mode re-estimates epochs after the first epoch
            self.accumulate = min(self.accumulate, len(self.train_loader) * self.epochs)
        if self.optimizer is None:
            iterations = (
                self.iters_per_epoch
                if self.args.iters_per_epoch
                else math.ceil(len(self.train_loader.dataset) / max(self.batch_size, self.args.nbs))
            ) * self.epochs
            if getattr(self, "_autotune_npu_format", False):
                from ultralytics.engine.npu_format import select_internal_format

                select_internal_format(self, iterations, weight_decay)
                self._autotune_npu_format = False
            self.optimizer = self.build_optimizer(
                model=self.model,
                name=self.args.optimizer,
                lr=self.args.lr0,
                momentum=self.args.momentum,
                decay=weight_decay,
                iterations=iterations,
            )
            self._setup_scheduler()
        else:
            for group in self.optimizer.param_groups:
                if group.get("param_group") in {"weight", "muon"}:
                    group["weight_decay"] = weight_decay

    def _restore_train_cycle_state(
        self, global_step: int = 0, data_cycle: int | None = None, data_cycle_batch: int | None = None
    ):
        """Restore train-loader progress for logical epochs."""
        cycle_size = max(int(self._train_cycle_size or 1), 1)
        global_step = max(int(global_step), 0)
        if data_cycle is None or data_cycle_batch is None:
            data_cycle, data_cycle_batch = divmod(global_step, cycle_size)
        data_cycle = max(int(data_cycle), 0)
        data_cycle_batch = max(int(data_cycle_batch), 0)
        if data_cycle_batch >= cycle_size:
            data_cycle += data_cycle_batch // cycle_size
            data_cycle_batch %= cycle_size
        self.global_step = global_step
        self.data_cycle = data_cycle
        self._data_cycle_batch = data_cycle_batch
        self._train_cycle_iterator = None

    def _invalidate_train_cycle_iterator(self):
        """Drop the active loader-cycle iterator so the next batch uses fresh loader state."""
        self._train_cycle_iterator = None

    def _start_train_cycle(self):
        """Start a full dataloader cycle and restore the intra-cycle offset if needed."""
        if RANK != -1 and hasattr(self.train_loader, "sampler") and hasattr(self.train_loader.sampler, "set_epoch"):
            self.train_loader.sampler.set_epoch(self.data_cycle)
        self._train_cycle_iterator = iter(self.train_loader)
        if self._data_cycle_batch:
            for _ in range(self._data_cycle_batch):
                try:
                    next(self._train_cycle_iterator)
                except StopIteration:
                    self.data_cycle += 1
                    self._data_cycle_batch = 0
                    self._train_cycle_iterator = None
                    self._start_train_cycle()
                    return

    def _next_train_batch(self):
        """Return the next batch while allowing logical epochs to span partial loader cycles."""
        if self._train_cycle_iterator is None:
            self._start_train_cycle()

        assert self._train_cycle_iterator is not None, "Train cycle iterator failed to initialize."
        try:
            batch = next(self._train_cycle_iterator)
        except StopIteration:
            self.data_cycle += 1
            self._data_cycle_batch = 0
            self._train_cycle_iterator = None
            self._start_train_cycle()
            assert self._train_cycle_iterator is not None, "Train cycle iterator failed to restart."
            batch = next(self._train_cycle_iterator)

        self._data_cycle_batch += 1
        if self._data_cycle_batch >= max(int(self._train_cycle_size or 1), 1):
            self.data_cycle += 1
            self._data_cycle_batch = 0
            self._train_cycle_iterator = None
        return batch

    def _setup_train(self):
        """Configure model, optimizer, dataloaders, and training utilities before the training loop."""
        if IS_ASCEND and self.device.type == "npu":
            from ultralytics.engine.npu_format import configure_internal_format

            jit_compile = get_ascend_jit_compile()
            if jit_compile is not None:
                torch.npu.set_compile_mode(jit_compile=jit_compile)
            self._autotune_npu_format = configure_internal_format(self.device, self.world_size)
            LOGGER.info(f"昇腾 JIT 编译配置：{jit_compile if jit_compile is not None else '沿用 TorchNPU 当前设置'}")
        ckpt = self.setup_model()
        if self.resume and ckpt:
            init_seeds(self.args.seed + 2 + RANK + ckpt.get("epoch", -1), deterministic=self.args.deterministic)
        self.model = self.model.to(self.device)
        # channels_last (NHWC) is CUDA-only: lossless and Tensor-Core friendly there, but numerically wrong
        # on MPS and no benefit on CPU. Not auto-enabled on Windows, where it measured 3x slower (#26105), or on
        # ROCm, where it measured ~90x slower on W7900D (MIOpen naive NHWC kernels) and 1.09x on MI300X (#27257).
        channels_last = self.args.channels_last is True or (
            self.args.channels_last is None and TORCH_1_11 and not WINDOWS and not torch.version.hip
        )
        if channels_last and self.device.type == "cuda":
            self.model = self.model.to(memory_format=torch.channels_last)
        elif self.args.channels_last:
            LOGGER.warning(f"'channels_last=True' is only supported on CUDA, ignoring on '{self.device.type}'.")
        self.set_model_attributes()

        # Check imgsz
        gs = int(self.model.stride.max() if hasattr(self.model, "stride") else 32)  # grid size (max stride)
        self.args.imgsz = check_imgsz(self.args.imgsz, stride=gs, floor=gs, max_dim=1)
        self.stride = gs  # for multiscale training

        # Prepare the final module structure before compile, DDP, and EMA wrap it.
        if self.args.quantize == 8:
            if self.resume and ckpt.get("modelopt"):
                restore_qat(self.model, ckpt["modelopt"])
            else:
                batch = self.batch_size // max(self.world_size, 1) if self.batch_size >= 1 else 16
                with torch_distributed_zero_first(LOCAL_RANK), override_configs(self.args, {"cache": False}):
                    calibration_loader = self.get_dataloader(
                        self.data["train"], batch_size=batch, rank=-1, mode="train"
                    )
                self.model = prepare_qat(self.model, calibration_loader, self.preprocess_batch)
                del calibration_loader

        # Compile model (knowledge distillation runs the wrapped model eagerly and relies on
        # find_unused_parameters under DDP for the frozen teacher, so disable compilation when distilling)
        if self.args.distill_model is not None and self.args.compile:
            LOGGER.warning("'compile' is not supported with knowledge distillation and will be disabled.")
            self.args.compile = False
        self.model = attempt_compile(self.model, device=self.device, mode=self.args.compile)

        # Freeze layers
        freeze_list = (
            self.args.freeze
            if isinstance(self.args.freeze, list)
            else range(self.args.freeze)
            if isinstance(self.args.freeze, int)
            else []
        )
        always_freeze_names = [".dfl"]  # always freeze these layers
        freeze_layer_names = [f"model.{x}." for x in freeze_list] + always_freeze_names
        if isinstance(unwrap_model(self.model), DistillationModel):
            freeze_layer_names.append("teacher_model.")
        self.freeze_layer_names = freeze_layer_names
        for k, v in self.model.named_parameters():
            # v.register_hook(lambda x: torch.nan_to_num(x))  # NaN to 0 (commented for erratic training results)
            if any(x in k for x in freeze_layer_names):
                LOGGER.info(f"Freezing layer '{k}'")
                v.requires_grad = False
            elif not v.requires_grad and v.dtype.is_floating_point:  # only floating point Tensor can require gradients
                LOGGER.warning(
                    f"setting 'requires_grad=True' for frozen layer '{k}'. "
                    "See ultralytics.engine.trainer for customization of frozen layers."
                )
                v.requires_grad = True
        if not any(v.requires_grad for v in self.model.parameters()):
            raise RuntimeError(
                f"'freeze={self.args.freeze}' froze the entire model with no trainable parameters left. "
                f"Reduce 'freeze' or pass a list of specific layer indices."
            )

        # 分别记录 AMP 开关和精度，避免与手动模型量化混用。
        self.amp_dtype = resolve_amp_dtype(self.args.amp)
        amp_enabled = torch.tensor(self.amp_dtype is not None, device=self.device)
        if amp_enabled and RANK in {-1, 0}:  # Single-GPU and DDP
            amp_enabled = torch.tensor(check_amp(self.model, self.amp_dtype), device=self.device)
        if RANK > -1 and self.world_size > 1:  # DDP
            amp_enabled = amp_enabled.int()  # gloo errors with boolean
            dist.broadcast(amp_enabled, src=0)  # broadcast from rank 0 to all other ranks
        self.amp_enabled = bool(amp_enabled)
        self.amp = self.amp_enabled  # compatibility alias for callbacks and task-specific trainers
        scaler_enabled = self._amp_uses_grad_scaler(self.amp_enabled, self.amp_dtype)
        if self.device.type == "npu":
            import torch_npu

            self.scaler = torch_npu.npu.amp.GradScaler(enabled=scaler_enabled)
        else:
            self.scaler = (
                torch.amp.GradScaler(self.device.type if self.device.type == "xpu" else "cuda", enabled=scaler_enabled)
                if TORCH_2_4
                else torch.cuda.amp.GradScaler(enabled=scaler_enabled)
            )
        if RANK in {-1, 0}:
            unwrapped_model = unwrap_model(self.model)
            if hasattr(unwrapped_model, "info"):
                unwrapped_model.info(imgsz=self.args.imgsz)

        # resume training would directly load DistillationModel so check here
        if self.args.distill_model is not None and not isinstance(unwrap_model(self.model), DistillationModel):
            self.model = DistillationModel(
                student_model=self.model, teacher_model=load_checkpoint(self.args.distill_model)[0]
            )

        # Batch size
        if self.batch_size < 1 and RANK == -1:  # single-GPU only, estimate best batch size
            self.args.batch = self.batch_size = self.auto_batch()

        # NPU Profile
        if PROFILE != "":
            assert IS_ASCEND, "此处profile仅适用于Ascend设备"

            profile_path = f"{self.save_dir}/profile"
            if os.path.exists(profile_path):
                shutil.rmtree(profile_path)
            experimental_config = torch.npu.torch_npu.profiler._ExperimentalConfig(
                export_type=[torch.npu.torch_npu.profiler.ExportType.Text],
                profiler_level=torch.npu.torch_npu.profiler.ProfilerLevel.Level1,
                mstx=False,  # 原参数名msprof_tx改为mstx，新版本依旧兼容原参数名msprof_tx
                aic_metrics=torch.npu.torch_npu.profiler.AiCMetrics.AiCoreNone,
                l2_cache=False,
                op_attr=False,
                data_simplification=False,
                record_op_args=False,
                gc_detect_threshold=None,
                host_sys=[],
                sys_io=False,
                sys_interconnection=False,
            )
            self.profiler = torch.npu.torch_npu.profiler.profile(
                activities=[
                    torch.npu.torch_npu.profiler.ProfilerActivity.CPU,
                    torch.npu.torch_npu.profiler.ProfilerActivity.NPU,
                ],
                schedule=torch.npu.torch_npu.profiler.schedule(wait=3, warmup=5, active=2, repeat=1, skip_first=1),
                on_trace_ready=torch.npu.torch_npu.profiler.tensorboard_trace_handler(profile_path),
                record_shapes=False,
                profile_memory=False,
                with_stack="stack" in PROFILE,
                with_modules="modules" in PROFILE,
                with_flops=False,
                experimental_config=experimental_config,
            )

        self._build_train_pipeline()
        self._wrap_ddp()

        self.validator = self.get_validator()
        self.set_class_weights()  # compute class weights after dataloader is ready
        self.ema = ModelEMA(self.model, batch_scale=self._ema_batch_scale())  # 保留上游类别权重初始化顺序
        if RANK in {-1, 0}:
            metric_keys = self.validator.metrics.keys + self.label_loss_items(prefix="val")
            self.metrics = dict(zip(metric_keys, [0] * len(metric_keys)))
            if self.args.plots:
                self.plot_training_labels()

        self.stopper, self.stop = EarlyStopping(patience=self.args.patience), False
        self.resume_training(ckpt)
        self.scheduler.last_epoch = self.start_epoch - 1  # do not move
        self.run_callbacks("on_pretrain_routine_end")

    @staticmethod
    def _amp_uses_grad_scaler(enabled: bool, dtype: torch.dtype | None) -> bool:
        """Return whether AMP requires loss scaling (FP16 only; BF16 has sufficient exponent range)."""
        return enabled and dtype == torch.float16

    def _do_train(self):
        """Perform the full training loop including setup, epoch iteration, validation, and final evaluation."""
        if self.world_size > 1:
            self._setup_ddp()
        self._setup_train()
        self._log_vram_target_config()
        progress_losses = (
            ProgressLossReadback(self.device, self.accelerator)
            if RANK == 0 and self.world_size > 1 and self.device.type == "npu"
            else None
        )

        nb = self.iters_per_epoch  # logical batches per epoch
        nw = self._get_warmup_iterations(nb)
        last_opt_step = -1
        acc0 = self.accumulate  # nominal (already capped) accumulate; warmup below ramps up to it, never past it
        self.epoch_time = None
        self.epoch_time_start = time.time()
        self.train_time_start = time.time()
        self.run_callbacks("on_train_start")
        duration = f"{self.args.time} hours..." if self.args.time else f"{self.epochs} epochs..."
        if self.args.iters_per_epoch:
            duration = duration[:-3] + f" ({self.iters_per_epoch} iters/epoch)..."
        LOGGER.info(
            f"Using {len(self.train_loader.dataset)} train, {len(self.test_loader.dataset)} val images for "
            f"fraction={self.args.fraction} at imgsz={self.args.imgsz}\n"
            f"Using {self.train_loader.num_workers * (self.world_size or 1)} dataloader workers\n"
            f"Logging results to {colorstr('bold', self.save_dir)}\n"
            f"Starting training for {duration}"
        )
        if self.args.close_mosaic:
            base_idx = (self.epochs - self.args.close_mosaic) * nb
            self.plot_idx.extend([base_idx, base_idx + 1, base_idx + 2])
        epoch = self.start_epoch
        mosaic_closed = not self.args.close_mosaic  # close once when the run enters its final close_mosaic epochs
        self.optimizer.zero_grad()  # zero any resumed gradients to ensure stability on train start
        self._oom_retries = 0  # OOM auto-reduce counter for first epoch
        while True:
            self.epoch = epoch
            self.run_callbacks("on_train_epoch_start")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # suppress 'Detected lr_scheduler.step() before optimizer.step()'
                self.scheduler.step()

            self._model_train()
            # Update dataloader attributes (optional)
            if not mosaic_closed and epoch >= self.epochs - self.args.close_mosaic:
                mosaic_closed = True
                self._close_dataloader_mosaic()
                self.train_loader.reset()
                self._invalidate_train_cycle_iterator()

            pbar = range(nb)
            if RANK in {-1, 0}:
                if self.loss_names:
                    LOGGER.info(self.progress_string())
                pbar = TQDM(pbar, total=nb)
            self.tloss = None

            if PROFILE:
                self.profiler.start()

            for i in pbar:
                batch = self._next_train_batch()
                self.run_callbacks("on_train_batch_start")
                # Warmup
                ni = i + nb * epoch
                self.batch_i = i
                if nw and ni <= nw:  # 预热结束时，使梯度累积、学习率和动量精确到达目标值
                    xi = [0, nw]  # x interp
                    self.accumulate = max(1, int(np.interp(ni, xi, [1, acc0]).round()))
                    for x in self.optimizer.param_groups:
                        # Bias lr falls from 0.1 to lr0, all other lrs rise from 0.0 to lr0
                        x["lr"] = float(
                            np.interp(
                                ni,
                                xi,
                                [
                                    self.args.warmup_bias_lr if x.get("param_group") == "bias" else 0.0,
                                    x["initial_lr"] * self.lf(epoch),
                                ],
                            )
                        )
                        if "momentum" in x:
                            x["momentum"] = float(np.interp(ni, xi, [self.args.warmup_momentum, self.args.momentum]))

                do_step = ni - last_opt_step >= self.accumulate

                # Forward
                try:
                    with self._gradient_sync_context(do_step):
                        with autocast(self.amp_enabled, device=self.device.type, dtype=self.amp_dtype):
                            batch = self.preprocess_batch(batch)
                            loss, self.loss_items = self._model_forward(batch)
                            self.loss = loss.sum() * self._get_ddp_loss_scale()
                            if not self.loss_names:  # derive loss names from the criterion's loss dict on first batch
                                self.loss_names = tuple(self.loss_items)
                                if RANK in {-1, 0}:
                                    LOGGER.info(self.progress_string())
                                    self.metrics.update(dict.fromkeys(self.label_loss_items(prefix="val"), 0.0))
                            self.tloss = (
                                self.loss_items
                                if self.tloss is None
                                else {k: (self.tloss[k] * i + v) / (i + 1) for k, v in self.loss_items.items()}
                            )

                        if progress_losses is not None and not pbar.disable:
                            progress_losses.submit(self.tloss)
                        # Backward
                        self.scaler.scale(self.loss).backward()
                except RuntimeError as e:
                    is_oom = "out of memory" in str(e).lower()  # torch.cuda.OutOfMemoryError requires torch>=1.13
                    if not is_oom and not any(
                        s in str(e)
                        for s in (
                            "CUBLAS_STATUS_ALLOC_FAILED",
                            "CUDNN_STATUS_INTERNAL_ERROR",
                            "unable to find an engine",
                        )
                    ):
                        raise
                    if epoch > self.start_epoch or self._oom_retries >= 3 or RANK != -1:
                        raise  # only auto-reduce during first epoch on single GPU, max 3 retries
                    self._oom_retries += 1
                    old_batch = self.train_loader.batch_size  # the loader clamps batch to the dataset size
                    self.args.batch = self.batch_size = max(old_batch // 2, 1)
                    error = f"{self.device.type.upper()} out of memory" if is_oom else "CUDA backend memory error"
                    LOGGER.warning(
                        f"{error} with batch={old_batch}. "
                        f"Reducing to batch={self.batch_size} and retrying ({self._oom_retries}/3)."
                    )
                    batch = loss = preds = None
                    self.loss = self.loss_items = self.tloss = None
                    if hasattr(self.train_loader, "close"):
                        self.train_loader.close()  # free the replaced loader's workers and prefetched batches
                    self._clear_memory()
                    self._build_train_pipeline()  # retain optimizer state across OOM retries
                    mosaic_closed = not self.args.close_mosaic  # the rebuilt loader reopened mosaic, re-arm the gate
                    self.validator.dataloader = self.test_loader  # the validator holds the pre-halving loader
                    self.scheduler.last_epoch = self.start_epoch - 1
                    nb = self.iters_per_epoch
                    nw = self._get_warmup_iterations(nb)
                    last_opt_step = -1
                    acc0 = self.accumulate  # 重建后使用新 batch 对应的梯度累积上限
                    self._restore_train_cycle_state(global_step=epoch * nb)
                    self.optimizer.zero_grad()
                    break  # restart epoch loop with reduced batch size
                self.global_step = ni + 1
                if do_step:
                    self.optimizer_step()
                    last_opt_step = ni

                    # Timed stopping
                    if self.args.time:
                        self.stop = (time.time() - self.train_time_start) > (self.args.time * 3600)
                        if RANK != -1:  # if DDP training
                            broadcast_list = [self.stop if RANK == 0 else None]
                            dist.broadcast_object_list(broadcast_list, 0)  # broadcast 'stop' to all ranks
                            self.stop = broadcast_list[0]
                        if self.stop:  # training time exceeded
                            break

                # Log
                if RANK in {-1, 0}:
                    if not pbar.disable:
                        display_losses = (
                            progress_losses.values(self.tloss) if progress_losses is not None else self.tloss.values()
                        )
                        pbar.set_description(
                            ("%11s" * 2 + "%11.4g" * (2 + len(self.tloss)))
                            % (
                                f"{epoch + 1}/{self.epochs}",
                                f"{self._get_memory():.3g}G",  # (GB) GPU memory util
                                *display_losses,
                                batch.get("cls", batch["img"]).shape[0],  # no. of instances
                                batch["img"].shape[-1],  # imgsz, i.e 640
                            )
                        )
                    if self.args.plots and ni in self.plot_idx:
                        self.plot_training_samples(batch, ni)

                self.run_callbacks("on_train_batch_end")

                if PROFILE:
                    self.profiler.step()
                    if i == 10:
                        from posixpath import dirname, basename

                        self.profiler.stop()
                        if RANK not in {-1, 0}:
                            exit()  # only analyze from rank 0
                        subprocess.run(
                            [
                                "msprof-analyze",
                                "advisor",
                                "all",
                                "-d",
                                dirname(self.profiler.prof_if.prof_path),
                                "-o",
                                dirname(dirname(self.profiler.prof_if.prof_path)),
                            ],
                        )
                        LOGGER.info(colorstr("bold", "blue", "msprof完成，开始压缩"))
                        subprocess.run(
                            [
                                "tar",
                                "-czf",
                                f"{self.save_dir}/profile.tar.gz",
                                "-C",
                                dirname(dirname(self.profiler.prof_if.prof_path)),
                                basename(dirname(self.profiler.prof_if.prof_path)),
                            ],
                        )
                        shutil.rmtree(dirname(self.profiler.prof_if.prof_path))
                        exit()

                if self.stop and RANK == -1:  # DDP ranks finish the epoch and share stop before validation
                    break  # allow external stop (e.g. platform cancellation) between batches
            else:
                # for/else: this block runs only when the for loop completes without break (no OOM retry)
                self._oom_retries = 0  # reset OOM counter after successful first epoch

            if self._oom_retries and not self.stop:
                continue  # OOM recovery broke the for loop, restart with reduced batch size

            if hasattr(unwrap_model(self.model).criterion, "update"):
                unwrap_model(self.model).criterion.update()

            self.lr = {f"lr/pg{ir}": x["lr"] for ir, x in enumerate(self.optimizer.param_groups)}  # for loggers

            self.run_callbacks("on_train_epoch_end")
            if RANK in {-1, 0}:
                self.ema.update_attr(self.model, include=["yaml", "nc", "args", "names", "stride", "class_weights"])

            # Validation
            if RANK != -1:  # an external stop (e.g. platform cancellation) is set on rank 0 only
                broadcast_list = [self.stop if RANK == 0 else None]
                dist.broadcast_object_list(broadcast_list, 0)  # all ranks must agree on validating below
                self.stop = broadcast_list[0]
            final_epoch = epoch + 1 >= self.epochs
            should_validate = self.args.val or final_epoch or self.stopper.possible_stop or self.stop
            should_save = self.args.save or final_epoch
            self._prepare_ema_for_eval_or_save(should_validate=should_validate, should_save=should_save)
            if should_validate:
                self.metrics, self.fitness = self.validate()
            self._maybe_apply_vram_target(epoch)

            # NaN recovery
            if self._handle_nan_recovery(epoch):
                last_opt_step = -1  # redo the epoch with normal step cadence, like the OOM restart
                self.optimizer.zero_grad()  # drop the corrupted pass's gradients, including NaNs still in .grad
                continue

            self.nan_recovery_attempts = 0
            if RANK in {-1, 0}:
                self.save_metrics(metrics={**self.label_loss_items(self.tloss), **self.metrics, **self.lr})
                self.stop |= self.stopper(epoch + 1, self.fitness) or final_epoch
                if self.args.time:
                    self.stop |= (time.time() - self.train_time_start) > (self.args.time * 3600)

                # Save model
                if should_save and self.save_model():
                    self.run_callbacks("on_model_save")

            if self.args.plots:
                self.plot_metrics(threaded=True)

            # Scheduler
            t = time.time()
            self.epoch_time = t - self.epoch_time_start
            self.epoch_time_start = t
            if self.args.time:
                mean_epoch_time = (t - self.train_time_start) / (epoch - self.start_epoch + 1)
                self.epochs = self.args.epochs = math.ceil(self.args.time * 3600 / mean_epoch_time)
                nw = self._get_warmup_iterations(nb)
                self._setup_scheduler()
                self.scheduler.last_epoch = self.epoch  # do not move
                self.stop |= epoch >= self.epochs  # stop if exceeded epochs
            self.run_callbacks("on_fit_epoch_end")
            # clear if memory utilization > 50%; always clear on MPS due to leak https://github.com/ultralytics/ultralytics/issues/22621
            self._clear_memory(None if self.device.type == "mps" else 0.5)

            # Early Stopping
            if RANK != -1:  # if DDP training
                broadcast_list = [self.stop if RANK == 0 else None]
                dist.broadcast_object_list(broadcast_list, 0)  # broadcast 'stop' to all ranks
                self.stop = broadcast_list[0]
            if self.stop:
                break  # must break all DDP ranks
            epoch += 1

        seconds = time.time() - self.train_time_start
        LOGGER.info(f"\n{epoch - self.start_epoch + 1} epochs completed in {seconds / 3600:.3f} hours.")
        # Do final val with best.pt
        self.final_eval()
        if RANK in {-1, 0}:
            if self.args.plots:
                self.plot_metrics()
            self.run_callbacks("on_train_end")
        self._clear_memory()
        for loader in (self.train_loader, self.test_loader):
            if hasattr(loader, "close"):
                loader.close()  # shut down persistent dataloader workers so none survive to interpreter exit

    def auto_batch(self):
        """Calculate optimal batch size based on model, dataset and device memory constraints."""
        with override_configs(self.args, overrides={"cache": False}):
            dataset = self.build_dataset(self.data["train"], mode="train", batch=16)
        dataset_size = len(dataset)
        dataset = getattr(dataset, "datasets", [dataset])  # concatenated datasets keep labels per subset

        def max_objects(subset):
            """优先使用元数据摘要，缺少缓存时才遍历当前子数据集的标签。"""
            cached_max = subset.get_max_num_obj() if hasattr(subset, "get_max_num_obj") else None
            if cached_max is not None:
                return cached_max
            return max((len(label["cls"]) for label in getattr(subset, "labels", ())), default=0)

        max_num_obj = max(map(max_objects, dataset), default=0) * 4  # mosaic
        del dataset  # free memory before profiling
        # Stride-aligned to match the true multi-scale max size; pyramid heads require stride-multiple inputs
        max_imgsz = math.ceil(self.args.imgsz * (1 + self.args.multi_scale) / self.stride) * self.stride
        return check_train_batch_size(
            model=self.model,
            imgsz=max_imgsz,
            amp=self.amp_enabled,
            amp_dtype=self.amp_dtype,
            batch=self.batch_size,
            max_num_obj=max_num_obj,
            dataset_size=dataset_size,
        )  # returns batch size

    @staticmethod
    def _format_vram_size(num_bytes: int | float) -> str:
        """Format VRAM bytes as a compact GiB string."""
        return f"{float(num_bytes) / 2**30:.3f}GiB"

    def _log_vram_target_config(self):
        """Log the parsed VRAM_TARGET configuration before training starts."""
        if RANK not in {-1, 0}:
            return
        raw = "未设置" if VRAM_TARGET_ENV is None else ("空字符串" if VRAM_TARGET_ENV == "" else VRAM_TARGET_ENV)
        actual = "False（关闭）" if VRAM_TARGET is False else f"{VRAM_TARGET:.4g}"
        LOGGER.info(colorstr("red", f"VRAM_TARGET配置：当前环境变量设置值={raw}，VRAM_TARGET实际数值={actual}。"))

    def _get_vram_reserved_total(self) -> tuple[int, int]:
        """Return reserved and total VRAM bytes for the current CUDA/NPU device."""
        accelerator = getattr(self, "accelerator", None)
        if accelerator is not None:
            return int(accelerator.memory_reserved()), int(accelerator.get_device_properties(self.device).total_memory)
        if self.device.type == "cuda":
            return int(torch.cuda.memory_reserved(self.device)), int(
                torch.cuda.get_device_properties(self.device).total_memory
            )
        if self.device.type == "npu" and hasattr(torch, "npu"):
            return int(torch.npu.memory_reserved()), int(torch.npu.get_device_properties(self.device).total_memory)
        return 0, 0

    def _sync_vram_device(self):
        """Synchronize the current CUDA/NPU device if available."""
        accelerator = getattr(self, "accelerator", None)
        if accelerator is not None and hasattr(accelerator, "synchronize"):
            try:
                accelerator.synchronize(self.device)
            except TypeError:
                accelerator.synchronize()
            return
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "npu" and hasattr(torch, "npu"):
            try:
                torch.npu.synchronize(self.device)
            except TypeError:
                torch.npu.synchronize()

    @staticmethod
    def _shutdown_loader_workers(loader) -> None:
        """在解释器退出前关闭持久化 dataloader workers。"""
        iterator = getattr(loader, "iterator", None)
        if iterator is None or not hasattr(iterator, "_shutdown_workers"):
            return
        try:
            iterator._shutdown_workers()
        except Exception:
            pass

    def _teardown_train_resources(self, *, completed: bool) -> None:
        """在加速器 context 仍有效时释放 dataloader 和分布式资源。"""
        distributed = self.world_size > 1 and dist.is_available() and dist.is_initialized()
        if distributed and not completed and self.device.type == "npu":
            # 异常退出时，各 rank 可能正处于不同的 collective。先中止 HCCL，唤醒仍在等待的 rank。
            try:
                backend = dist.group.WORLD._get_backend(self.device)
                backend.abort_hccl_comm("昇腾分布式训练提前退出")
            except (AttributeError, RuntimeError) as error:
                LOGGER.warning(f"关闭 HCCL 通信时出错：{error}")
        self._shutdown_loader_workers(getattr(self, "train_loader", None))
        self._shutdown_loader_workers(getattr(self, "test_loader", None))
        if not distributed:
            return
        try:
            if completed:
                self._sync_vram_device()
            if isinstance(self.model, nn.parallel.DistributedDataParallel):
                self.model = self.model.module
            if completed:
                gc.collect()
                dist.barrier()
        finally:
            dist.destroy_process_group()

    @staticmethod
    def _is_vram_oom_error(error: Exception) -> bool:
        """Return True when an exception looks like an accelerator OOM."""
        message = str(error).lower()
        return isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in message or "oom" in message

    def _maybe_apply_vram_target(self, epoch: int):
        """Reserve a uint8 tensor after epoch 3 to make process VRAM usage reach VRAM_TARGET."""
        if (
            self._vram_target_applied
            or VRAM_TARGET is False
            or epoch + 1 < 3
            or self.device.type not in {"cuda", "npu"}
        ):
            return

        reserved, total = self._get_vram_reserved_total()
        if total <= 0:
            self._vram_target_applied = True
            LOGGER.warning("VRAM_TARGET显存填充跳过：无法获取当前设备的显存总容量。")
            return

        target_bytes = int(total * float(VRAM_TARGET))
        fill_bytes = max(target_bytes - reserved, 0)
        tensor_shape = (fill_bytes,)
        expected_reserved = reserved + fill_bytes

        try:
            self._sync_vram_device()
            if fill_bytes:
                self._vram_target_reserve = torch.empty(tensor_shape, dtype=torch.uint8, device=self.device)
            self._sync_vram_device()
            current_reserved, _ = self._get_vram_reserved_total()
        except Exception as e:
            if not self._is_vram_oom_error(e):
                raise
            self._vram_target_applied = True
            LOGGER.warning(f"VRAM_TARGET显存填充失败：准备填充tensor shape={tensor_shape} 时显存不足，错误信息：{e}")
            return

        self._vram_target_applied = True
        LOGGER.info(
            colorstr(
                "blue",
                "VRAM_TARGET显存填充完成："
                f"填充前VRAM占用大小={self._format_vram_size(reserved)}，百分比={reserved / total * 100:.2f}%；"
                f"预计准备填充的tensor shape={tensor_shape}，dtype=torch.uint8；"
                f"预计填充完后的VRAM占用大小={self._format_vram_size(expected_reserved)}，"
                f"百分比={expected_reserved / total * 100:.2f}%；"
                f"当前VRAM占用大小={self._format_vram_size(current_reserved)}，"
                f"百分比={current_reserved / total * 100:.2f}%。",
            )
        )

    def _get_memory(self, fraction=False):
        """Get accelerator memory utilization in GB or as a fraction of total memory."""
        memory, total = 0, 0
        if self.device.type == "mps":
            memory = torch.mps.driver_allocated_memory()
            if fraction:
                return __import__("psutil").virtual_memory().percent / 100
        elif self.device.type != "cpu":
            memory, total = self._get_vram_reserved_total()
        return ((memory / total) if total > 0 else 0) if fraction else (memory / 2**30)

    def _clear_memory(self, threshold: float | None = None):
        """Clear accelerator memory by calling garbage collector and emptying cache."""
        if not EMPTY_VRAM_CACHE:
            return
        if threshold:
            assert 0 <= threshold <= 1, "Threshold must be between 0 and 1."
            if self._get_memory(fraction=True) <= threshold:
                return
        gc.collect()
        if self.device.type == "mps":
            torch.mps.empty_cache()
        elif self.device.type == "cpu":
            return
        else:
            self.accelerator.empty_cache()

    def read_results_csv(self):
        """Read results.csv into a dictionary of training history by column."""
        try:
            return _read_results_csv(self.csv)
        except (OSError, ValueError):
            return {}

    def _model_forward(self, batch):
        """执行训练前向，编译时将损失计算保留在图外。"""
        if self.args.compile:
            preds = self.model(batch["img"])
            return unwrap_model(self.model).loss(batch, preds)
        return self.model(batch)

    def _get_ddp_static_graph(self) -> bool:
        """默认编译训练使用静态 DDP 图，允许动态训练任务单独覆盖。"""
        return bool(self.args.compile)

    def _get_ddp_loss_scale(self) -> int:
        """补偿 DDP 梯度平均，保持默认任务的 batch 求和损失约定。"""
        return self.world_size if RANK != -1 else 1

    def _model_train(self):
        """Set model in training mode."""
        self.model.train()
        # Freeze BN stat
        for n, m in self.model.named_modules():
            if any(filter(lambda f: f in n, self.freeze_layer_names)) and isinstance(m, nn.BatchNorm2d):
                m.eval()

    def save_model(self):
        """Save model training checkpoints with additional metadata.

        Returns:
            (bool): True once the checkpoints have been written.
        """
        import io

        model = deepcopy(unwrap_model(self.model)).float()
        for v in model.state_dict().values():
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                torch.nan_to_num_(v)

        # 临时 NaN/Inf 会永久污染 EMA，先用有限的实时模型张量回填，再在序列化副本上做兜底清理。
        ema = unwrap_model(self.ema.ema)
        if not all(torch.isfinite(v).all() for v in ema.state_dict().values() if isinstance(v, torch.Tensor)):
            model_sd = unwrap_model(self.model).state_dict()
            for k, v in ema.state_dict().items():
                if isinstance(v, torch.Tensor) and not torch.isfinite(v).all() and torch.isfinite(model_sd[k]).all():
                    v.copy_(model_sd[k])
        # Serialize NCHW regardless of channels_last training: released versions fuse with .view(), which crashes on
        # NHWC-strided checkpoint weights, and trainer/predictor re-apply channels_last at setup anyway.
        modelopt = qat_state(ema)
        ema = deepcopy(ema).half().to(memory_format=torch.contiguous_format)
        if hasattr(ema, "criterion"):
            ema.criterion = None  # strip training-only state from the serialization snapshot
        # Clamp fp16 serialization overflow without mutating the live EMA.
        for v in ema.state_dict().values():
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                torch.nan_to_num_(v)

        # Serialize ckpt to a byte buffer once (faster than repeated torch.save() calls)
        strip_qat(ema)
        strip_qat(model)  # 原始权重副本也沿用上游可序列化的 QAT 保存方式。
        buffer = io.BytesIO()
        torch.save(
            {
                "epoch": self.epoch,
                "global_step": self.global_step,
                "data_cycle": self.data_cycle,
                "data_cycle_batch": self._data_cycle_batch,
                "best_fitness": self.best_fitness,
                "stopper": {"best_fitness": self.stopper.best_fitness, "best_epoch": self.stopper.best_epoch},
                "model": model,
                "ema": ema,
                "updates": self.ema.updates,
                "modelopt": modelopt,  # quantization state of a QAT model, restored by load_checkpoint()
                "optimizer": convert_optimizer_state_dict_to_fp16(deepcopy(self.optimizer.state_dict())),
                "scaler": self.scaler.state_dict(),
                "train_args": vars(self.args),  # save as dict
                "train_metrics": {**self.metrics, "fitness": self.fitness},
                "train_results": self.read_results_csv(),
                "date": datetime.now().astimezone().isoformat(),
                "version": __version__,
                "git": {
                    "root": str(GIT.root),
                    "branch": GIT.branch,
                    "commit": GIT.commit,
                    "message": GIT.message,
                    "origin": GIT.origin,
                },
                "license": "AGPL-3.0 (https://ultralytics.com/license)",
                "docs": "https://docs.ultralytics.com",
            },
            buffer,
        )
        serialized_ckpt = buffer.getvalue()  # get the serialized content to save

        # Save checkpoints
        self.wdir.mkdir(parents=True, exist_ok=True)  # ensure weights directory exists
        self.last.write_bytes(serialized_ckpt)  # save last.pt
        if not hasattr(self, "_saved_checkpoints"):
            self._saved_checkpoints = set()
        self._saved_checkpoints.add(self.last)
        if self.best_fitness == self.fitness:
            self.best.write_bytes(serialized_ckpt)  # save best.pt
            self._saved_checkpoints.add(self.best)
        if (self.save_period > 0) and (self.epoch % self.save_period == 0):
            (self.wdir / f"epoch{self.epoch}.pt").write_bytes(serialized_ckpt)  # save epoch, i.e. 'epoch3.pt'
        return True

    def _get_training_checkpoint(self):
        """只选择本轮成功写入的检查点，避免复用目录中的旧文件。"""
        written = getattr(self, "_saved_checkpoints", set())
        for name in ("best", "last"):
            path = getattr(self, name, None)
            if path is not None and Path(path) in written and Path(path).is_file():
                return Path(path)
        return None

    def _get_training_result(self):
        """取得本轮检查点或独立的内存模型，同时支持自定义训练器。"""
        received = getattr(self, "_training_result", None)
        if received is not None:
            return received
        checkpoint = BaseTrainer._get_training_checkpoint(self)
        metrics = getattr(getattr(self, "validator", None), "metrics", None)
        if metrics is None:
            metrics = getattr(self, "metrics", None)
        args = vars(self.args).copy()
        result = {"checkpoint": str(checkpoint) if checkpoint else None, "metrics": metrics, "train_args": args}
        if checkpoint is None:
            source = getattr(getattr(self, "ema", None), "ema", None)
            if source is None:
                source = getattr(self, "model", None)
            if not isinstance(source, nn.Module):
                raise RuntimeError("训练结果不可用：本轮没有检查点，也没有可交接的训练模型。")
            source = unwrap_model(source)
            source = getattr(source, "student_model", source)
            model = deepcopy(source).float().eval()
            model.args = args
            if hasattr(model, "criterion"):
                model.criterion = None
            if hasattr(model, "pt_path"):
                del model.pt_path
            result["model"] = model
        return result

    def _save_training_result(self, path):
        """主 rank 原子发布本次启动的结果；无正式权重时序列化内存模型。"""
        if RANK not in {-1, 0}:
            return
        from ultralytics.utils.patches import torch_save

        result = self._get_training_result()
        if "model" in result:
            result["model"] = result["model"].cpu()
            result["modelopt"] = qat_state(result["model"])
            strip_qat(result["model"])
        path = Path(path)
        temporary = path.with_suffix(path.suffix + ".tmp")
        try:
            torch_save(result, temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def _load_training_result(path):
        """读取本次启动结果，并恢复临时内存快照携带的 QAT 状态。"""
        from ultralytics.utils.patches import torch_load

        if not Path(path).is_file():
            raise RuntimeError(f"分布式训练结果未生成：{path}")
        result = torch_load(path, map_location="cpu")
        if result.get("modelopt") is not None:
            restore_qat(result["model"], result["modelopt"])
        return result

    def get_dataset(self):
        """Get train and validation datasets from data dictionary.

        Returns:
            (dict): A dictionary containing the training/validation/test dataset and category names.

        Raises:
            RuntimeError: If the dataset cannot be found or checked.
        """
        try:
            self.args.data = convert_ndjson_to_yolo_if_needed(self.args.data, self.args.fraction, split=self.args.split)

            data = (check_cls_dataset if self.args.task == "classify" else check_det_dataset)(
                self.args.data, split=self.args.split
            )
            if "yaml_file" in data:
                self.args.data = data["yaml_file"]  # for validating 'yolo train data=url.zip' usage
        except Exception as e:
            raise RuntimeError(emojis(f"Dataset '{clean_url(self.args.data)}' error ❌ {e}")) from e
        if self.args.single_cls:
            LOGGER.info("Overriding class names with single class.")
            data["names"] = {0: "item"}
            data["nc"] = 1
        return data

    def setup_model(self):
        """Load, create, or download model for any task.

        Returns:
            (dict | None): Checkpoint to resume training from, or None if no checkpoint is loaded.
        """
        if isinstance(self.model, torch.nn.Module):  # if model is loaded beforehand. No setup needed
            return

        cfg, weights = self.model, None
        ckpt = None
        if str(self.model).lower().endswith(".pt"):
            weights, ckpt = load_checkpoint(self.model)
            cfg = weights.yaml
        if self.resume:  # load_checkpoint() returns the student, rebuild a distillation run from its wrapper
            weights = ckpt.get("ema") or ckpt.get("model")
        elif isinstance(self.args.pretrained, (str, Path)):
            weights, _ = load_checkpoint(self.args.pretrained)
        elif self.args.pretrained is False:
            weights = None

        # rebuild DistillationModel from resuming checkpoint
        if isinstance(weights, DistillationModel):
            if RANK in {-1, 0}:
                LOGGER.info("Resuming training DistillationModel from checkpoint weights")
            student_model = self.get_model(cfg=cfg, weights=weights.student_model, verbose=RANK in {-1, 0})
            student_model.args = self.args
            # teacher is stripped from the checkpoint to save memory/disk; rebuild it from the distill_model path
            teacher_model = (
                weights.teacher_model
                if weights.teacher_model is not None
                else load_checkpoint(self.args.distill_model)[0]
            )
            model = DistillationModel(student_model=student_model, teacher_model=teacher_model)
            if getattr(weights, "projector", None) is not None:
                model.projector.load_state_dict(weights.projector.state_dict())  # restore the trained projector
            model.criterion = None
            self.model = model
        else:
            self.model = self.get_model(cfg=cfg, weights=weights, verbose=RANK in {-1, 0})  # calls Model(cfg, weights)
        return ckpt

    def optimizer_step(self):
        """Perform a single step of the training optimizer with gradient clipping and EMA update."""
        self.scaler.unscale_(self.optimizer)  # unscale gradients
        fused_grad_clip, use_fused_grad_clip = None, False
        if IS_ASCEND and self.device.type == "npu":
            fused_grad_clip = getattr(self.optimizer, "clip_grad_norm_fused_", None)
            use_fused_grad_clip = (
                USE_ASCEND_FUSED_GRAD_CLIP
                if USE_ASCEND_FUSED_GRAD_CLIP is not None
                else USE_ASCEND_FUSED_OPTIMIZER is not False and fused_grad_clip is not None
            )
        if use_fused_grad_clip:
            if fused_grad_clip is None:
                raise RuntimeError("USE_ASCEND_FUSED_GRAD_CLIP=1 需要优化器具有方法 clip_grad_norm_fused_().")
            fused_grad_clip(max_norm=10, norm_type=2)
        elif self.device.type == "npu" and TORCH_2_0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0, foreach=False)
        else:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
        if self.device.type == "npu" and RANK > 0:
            with redirect_stdout(io.StringIO()):
                self.scaler.step(self.optimizer)
                self.scaler.update()
        else:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        self.optimizer.zero_grad()
        if self.ema:
            self.ema.update(self.model)

    def _ema_batch_scale(self) -> float:
        """Return effective optimizer-step batch size normalized by nominal batch size for EMA decay."""
        accumulate = max(int(getattr(self, "accumulate", 1)), 1)
        nbs = max(float(getattr(self.args, "nbs", 64)), 1.0)
        return max(float(self.batch_size) * accumulate / nbs, 1e-12)

    def preprocess_batch(self, batch):
        """Allow custom preprocessing of model inputs and ground truths depending on task type."""
        return batch

    @staticmethod
    def _ema_bn_modules(model):
        """Return BatchNorm modules whose running statistics can be recalibrated."""
        return [
            m
            for m in model.modules()
            if isinstance(m, nn.modules.batchnorm._BatchNorm)
            and m.track_running_stats
            and isinstance(m.running_mean, torch.Tensor)
            and isinstance(m.running_var, torch.Tensor)
            and m.running_mean.is_floating_point()
            and m.running_var.is_floating_point()
        ]

    def _build_ema_bn_calibration_loader(self):
        """Build an independent train dataloader for EMA BN calibration without consuming the main train iterator."""
        from ultralytics.data import build_dataloader

        batch_size = int(getattr(self.train_loader, "batch_size", 0) or self.batch_size // max(self.world_size, 1))
        rank = dist.get_rank() if self.world_size > 1 and dist.is_available() and dist.is_initialized() else -1
        loader = build_dataloader(
            self.train_loader.dataset,
            batch=max(batch_size, 1),
            workers=self.args.workers,
            shuffle=True,
            rank=rank,
            drop_last=False,
            pin_memory=False,
        )
        sampler = getattr(loader, "sampler", None)
        if rank != -1 and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(self.epoch)
            if hasattr(loader, "reset"):
                loader.reset()
        return loader

    def _distributed_batch_counts(self, local_count: int) -> list[int]:
        """Gather per-rank batch image counts for exact global calibration sample accounting."""
        distributed = self.world_size > 1 and dist.is_available() and dist.is_initialized()
        if not distributed:
            return [int(local_count)]
        count = torch.tensor([int(local_count)], device=self.device, dtype=torch.long)
        gathered = [torch.zeros_like(count) for _ in range(self.world_size)]
        dist.all_gather(gathered, count)
        return [int(x.item()) for x in gathered]

    def _calibrate_ema_bn(self):
        """Recompute EMA BatchNorm running stats from train-distribution images using distributed precise moments."""
        if not self.ema:
            return
        model = unwrap_model(self.ema.ema)
        bn_modules = self._ema_bn_modules(model)
        if not bn_modules or not hasattr(self, "train_loader") or not hasattr(self.train_loader, "dataset"):
            return

        target_images = min(8192, len(self.train_loader.dataset))
        if target_images <= 0:
            return

        calibration_loader = self._build_ema_bn_calibration_loader()
        # if RANK in {-1, 0}:
        #     LOGGER.info(f"重估 EMA BN 统计：使用 {target_images} 张训练图片。")
        self._update_ema_bn_stats(model, calibration_loader, target_images, bn_modules)
        del calibration_loader

    def _prepare_ema_for_eval_or_save(self, should_validate: bool, should_save: bool):
        """Calibrate EMA BN stats before validation or checkpoint serialization when needed."""
        if not (should_validate or should_save):
            return
        self._clear_memory(None if self.device.type == "mps" else 0.5)  # prevent VRAM spike
        self._calibrate_ema_bn()

    def _update_ema_bn_stats(self, model, dataloader, target_images: int, bn_modules=None):
        """Update EMA BN running_mean/running_var from dataloader activation moments."""
        bn_modules = bn_modules or self._ema_bn_modules(model)
        if not bn_modules or target_images <= 0:
            return

        distributed = self.world_size > 1 and dist.is_available() and dist.is_initialized()
        rank = dist.get_rank() if distributed else 0
        stats = {}
        handles = []
        local_take = [0]

        for module in bn_modules:
            stats[module] = {
                "sum": torch.zeros_like(module.running_mean, dtype=torch.float32, device=module.running_mean.device),
                "sum_sq": torch.zeros_like(module.running_var, dtype=torch.float32, device=module.running_var.device),
                "count": torch.zeros(1, dtype=torch.float32, device=module.running_mean.device),
            }

            def hook(mod, inputs, _output, *, stat=stats[module]):
                x = inputs[0] if inputs else None
                take = min(int(local_take[0]), int(x.shape[0])) if isinstance(x, torch.Tensor) and x.ndim >= 2 else 0
                if take <= 0 or not x.is_floating_point():
                    return
                x = x[:take].detach().float()
                dims = [0, *range(2, x.ndim)]
                stat["sum"] += x.sum(dim=dims)
                stat["sum_sq"] += x.square().sum(dim=dims)
                stat["count"] += x.numel() // x.shape[1]

            handles.append(module.register_forward_hook(hook))

        model_training = model.training
        bn_states = [(m, m.training, m.momentum) for m in bn_modules]
        seen_images = 0
        calibration_batches = 0

        try:
            model.eval()
            for module in bn_modules:
                module.train()
                module.momentum = 0.0

            with torch.no_grad():
                for batch in dataloader:
                    batch = self.preprocess_batch(batch)
                    local_count = int(batch["img"].shape[0])
                    counts = self._distributed_batch_counts(local_count)
                    remaining = target_images - seen_images
                    if remaining <= 0:
                        break
                    prefix = sum(counts[:rank])
                    local_take[0] = max(min(remaining - prefix, local_count), 0)
                    global_take = min(sum(counts), remaining)
                    if local_take[0] > 0:
                        images = batch["img"][: local_take[0]]
                        with autocast(self.amp_enabled, device=self.device.type, dtype=self.amp_dtype):
                            model(images)
                    seen_images += global_take
                    calibration_batches += 1
                    if seen_images >= target_images:
                        break

            for module, stat in stats.items():
                packed = torch.cat((stat["sum"], stat["sum_sq"], stat["count"]))
                if distributed:
                    dist.all_reduce(packed, op=dist.ReduceOp.SUM)
                channels = module.running_mean.numel()
                count = packed[-1].clamp_min(1.0)
                mean = packed[:channels] / count
                var = packed[channels : 2 * channels] / count - mean.square()
                module.running_mean.copy_(mean.to(device=module.running_mean.device, dtype=module.running_mean.dtype))
                module.running_var.copy_(
                    var.clamp_min_(0).to(device=module.running_var.device, dtype=module.running_var.dtype)
                )
                if module.num_batches_tracked is not None:
                    module.num_batches_tracked.fill_(max(calibration_batches, 1))
        finally:
            for handle in handles:
                handle.remove()
            for module, training, momentum in bn_states:
                module.train(training)
                module.momentum = momentum
            model.train(model_training)

    def validate(self):
        """Run validation on val set using self.validator.

        Returns:
            (tuple): A tuple containing:
                - metrics (dict | None): Dictionary of validation metrics, or None if validation was skipped.
                - fitness (float | None): Fitness score for the validation, or None if validation was skipped.
        """
        if self.ema and self.world_size > 1:
            # Sync EMA buffers from rank 0 to all ranks
            for buffer in self.ema.ema.buffers():
                dist.broadcast(buffer, src=0)
        metrics = self.validator(self)
        if metrics is None:
            return None, None
        fitness = metrics.pop("fitness", -self.loss.detach().cpu().numpy())  # use loss as fitness measure if not found
        if self.best_fitness is None or self.best_fitness < fitness:
            self.best_fitness = fitness
        return metrics, fitness

    def get_model(self, cfg=None, weights=None, verbose=True):
        """Raise NotImplementedError (must return a model built from cfg and weights in subclasses)."""
        raise NotImplementedError("This task trainer doesn't support loading cfg files")

    def get_validator(self):
        """Raise NotImplementedError (must be implemented by subclasses)."""
        raise NotImplementedError("get_validator function not implemented in trainer")

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        """Raise NotImplementedError (must return a `torch.utils.data.DataLoader` in subclasses)."""
        raise NotImplementedError("get_dataloader function not implemented in trainer")

    def build_dataset(self, img_path, mode="train", batch=None):
        """Build dataset."""
        raise NotImplementedError("build_dataset function not implemented in trainer")

    def label_loss_items(self, loss_items=None, prefix="train"):
        """Return a loss dict with labeled training loss items, or a list of loss names if loss_items is None."""
        if loss_items is None:
            return [f"{prefix}/{x}" for x in self.loss_names]
        return {f"{prefix}/{k}": round(float(v), 5) for k, v in loss_items.items()}

    def set_model_attributes(self):
        """Set or update model parameters before training."""
        self.model.names = self.data["names"]

    def get_class_counts(self):
        """Return per-class training label counts for cls_pw weighting; empty skips weighting. Override in subclasses."""
        return np.zeros(0)

    def compute_class_weights(self, class_counts):
        """Return inverse-frequency weights raised to cls_pw, giving classes without train labels the mean weight."""
        present = class_counts > 0
        weights = (1.0 / np.where(present, class_counts, 1.0)) ** self.args.cls_pw
        return np.where(present, weights, weights[present].mean())

    def set_class_weights(self):
        """Compute and set class weights for handling class imbalance.

        Class weights are computed based on inverse class frequency in the training dataset,
        raised to the power of cls_pw (0 < cls_pw <= 1 dampens; values are restricted to the range [0, 1]).
        Final weights are normalized so their mean equals 1.0.
        """
        assert 0 <= self.args.cls_pw <= 1.0, "cls_pw must be in the range [0, 1]"
        if self.args.cls_pw == 0.0:
            return
        class_counts = self.get_class_counts()
        if not class_counts.any():  # nothing counted (e.g. missing/unreadable masks); keep default weights
            return
        weights = self.compute_class_weights(class_counts)
        weights = weights / weights.mean()  # normalize so mean equals 1.0
        model = unwrap_model(self.model)
        if hasattr(model, "student_model"):
            model = model.student_model  # distillation: the student model builds the loss criterion
        model.class_weights = torch.from_numpy(weights).to(self.device)
        LOGGER.info(f"Class weights: {model.class_weights.cpu().numpy().round(3)}")

    def progress_string(self):
        """Return a string describing training progress."""
        return ""

    # TODO: may need to put these following functions into callback
    def plot_training_samples(self, batch, ni):
        """Plot training samples during YOLO training."""

    def plot_training_labels(self):
        """Plot training labels for YOLO model."""

    def save_metrics(self, metrics):
        """Save training metrics to a CSV file."""
        metrics = dict(metrics)
        if "fitness" not in metrics:
            fitness = 0.0 if getattr(self, "fitness", None) is None else self.fitness
            metrics_with_fitness, inserted = {}, False
            for k, v in metrics.items():
                if not inserted and k.startswith("lr/"):
                    metrics_with_fitness["fitness"] = fitness
                    inserted = True
                metrics_with_fitness[k] = v
            if not inserted:
                metrics_with_fitness["fitness"] = fitness
            metrics = metrics_with_fitness

        self.csv.parent.mkdir(parents=True, exist_ok=True)  # ensure parent directory exists
        if self.csv.exists():
            lines = self.csv.read_text(encoding="utf-8").splitlines()
            if lines:
                header = lines[0].split(",")
                if "fitness" not in header:
                    insert_at = next((i for i, k in enumerate(header) if k.startswith("lr/")), len(header))
                    header.insert(insert_at, "fitness")
                    updated = [",".join(header)]
                    for line in lines[1:]:
                        row = line.split(",")
                        row.insert(min(insert_at, len(row)), "nan")
                        updated.append(",".join(row))
                    self.csv.write_text("\n".join(updated) + "\n", encoding="utf-8")

        keys, vals = list(metrics.keys()), list(metrics.values())
        n = len(metrics) + 2  # number of cols
        t = time.time() - self.train_time_start
        s = "" if self.csv.exists() else ("%s," * n % ("epoch", "time", *keys)).rstrip(",") + "\n"
        with open(self.csv, "a", encoding="utf-8") as f:
            f.write(s + ("%.6g," * n % (self.epoch + 1, t, *vals)).rstrip(",") + "\n")

    def _ensure_plot_thread_state(self):
        """Initialize async plot state for trainers created without __init__ in tests."""
        if not hasattr(self, "_plot_lock"):
            self._plot_thread = None
            self._plot_pending = False
            self._plot_lock = threading.Lock()

    def _plot_metrics_worker(self):
        """Run plot_metrics in a single background worker, coalescing pending requests."""
        while True:
            try:
                plot_results(file=self.csv, on_plot=self.on_plot)  # save results.png
            except Exception as e:
                LOGGER.warning(f"Plotting error in background thread: {e}")
            with self._plot_lock:
                if self._plot_pending:
                    self._plot_pending = False
                    continue
                self._plot_thread = None
                return

    def _wait_for_plot_metrics(self, discard_pending: bool = False):
        """Wait for any background metrics plotting to finish."""
        self._ensure_plot_thread_state()
        while True:
            with self._plot_lock:
                if discard_pending:
                    self._plot_pending = False
                thread = self._plot_thread
            if thread is None:
                return
            thread.join()

    def plot_metrics(self, threaded: bool = False):
        """Plot metrics from a CSV file."""
        self._ensure_plot_thread_state()
        if not threaded:
            self._wait_for_plot_metrics(discard_pending=True)
            plot_results(file=self.csv, on_plot=self.on_plot)  # save results.png
            return None

        with self._plot_lock:
            if self._plot_thread and self._plot_thread.is_alive():
                self._plot_pending = True
                return self._plot_thread
            self._plot_pending = False
            self._plot_thread = threading.Thread(target=self._plot_metrics_worker, daemon=True)
            self._plot_thread.start()
            return self._plot_thread

    def on_plot(self, name, data=None):
        """Register plots (e.g. to be consumed in callbacks)."""
        path = Path(name)
        self.plots[path] = {"data": data, "timestamp": time.time()}

    def final_eval(self):
        """Perform final evaluation and validation for the YOLO model."""
        model = self._get_training_checkpoint()
        if RANK != -1 and getattr(self, "world_size", 1) > 1:
            selected = [str(model) if model is not None else None]
            dist.broadcast_object_list(selected, src=0)
            model = Path(selected[0]) if selected[0] is not None else None
        with torch_distributed_zero_first(LOCAL_RANK):  # strip only on GPU 0; other GPUs should wait
            if RANK in {-1, 0}:
                last_written = self.last in getattr(self, "_saved_checkpoints", set()) and self.last.exists()
                ckpt = strip_optimizer(self.last) if last_written else {}
                if model and model != self.last:
                    # update best.pt train_metrics from last.pt
                    strip_optimizer(model, updates={"train_results": ckpt.get("train_results")})
        if model:
            LOGGER.info(f"\nValidating {model}...")
            self.validator.args.plots = self.args.plots
            self.validator.args.compile = False  # disable final val compile as too slow
            self.validator.args.amp = (
                False if not self.amp_enabled else "bf16" if self.amp_dtype == torch.bfloat16 else "fp16"
            )
            self.metrics = self.validator(model=model)
            self.metrics.pop("fitness", None)
            self.epoch += 1  # log best metrics at step epochs+1, not overwriting last epoch
            self.run_callbacks("on_fit_epoch_end")
            self.epoch -= 1  # restore epoch

    def check_resume(self, overrides):
        """Check if resume checkpoint exists and update arguments accordingly."""
        resume = self.args.resume
        if resume:
            try:
                exists = isinstance(resume, (str, Path)) and Path(resume).exists()
                last = Path(check_file(resume) if exists else get_latest_run())
                ckpt_args = load_checkpoint(last)[0].args
            except Exception as e:
                raise FileNotFoundError(
                    "Resume checkpoint not found. Please pass a valid checkpoint to resume from, "
                    "i.e. 'yolo train resume model=path/to/last.pt'"
                ) from e
            if self.args.data:
                ckpt_args["data"] = self.args.data

            resume = True
            self.args = get_cfg(ckpt_args)
            self.args.model = self.args.resume = str(last)  # reinstate model
            allowed = {  # 恢复训练时允许调整资源、训练时长及输出配置
                "epochs",
                "imgsz",
                "batch",
                "device",
                "close_mosaic",
                "iters_per_epoch",
                "augmentations",
                "save_period",
                "workers",
                "cache",
                "patience",
                "time",
                "freeze",
                "val",
                "plots",
                "channels_last",
                "distill_model",
                "save_dir",
            }
            ignored = []
            for k, v in overrides.items():
                if k in allowed:
                    setattr(self.args, k, v)
                elif k not in {"model", "data", "mode", "resume", "pretrained"} and v != getattr(self.args, k, None):
                    ignored.append(k)
            if ignored:
                LOGGER.warning(f"Resume ignores {ignored}, using checkpoint values. Start a new run to change them.")
        self.resume = resume

    def _load_checkpoint_state(self, ckpt):
        """Load optimizer, scaler, EMA, best_fitness, and early stopping state from checkpoint."""
        if ckpt.get("optimizer") is not None:
            for saved, group in zip(ckpt["optimizer"]["param_groups"], self.optimizer.param_groups):
                saved["fused"] = group.get("fused")  # runtime device, not the checkpoint, picks the kernel
            self.optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt.get("scaler"):
            self.scaler.load_state_dict(ckpt["scaler"])
        if self.ema and ckpt.get("ema"):
            self.ema = ModelEMA(  # validation with EMA creates inference tensors that can't be updated
                self.model, batch_scale=self._ema_batch_scale()
            )
            # A QAT checkpoint serializes its EMA without quantizers, but load_checkpoint() re-applied them in place
            # to this very module, so the strict load below still matches the QAT-structured EMA built above.
            self.ema.ema.load_state_dict(ckpt["ema"].float().state_dict())
            self.ema.updates = ckpt["updates"]
        self.best_fitness = ckpt.get("best_fitness")
        self.stopper.__dict__.update(ckpt.get("stopper") or {})  # older checkpoints keep a fresh stopper
        self._restore_train_cycle_state(
            global_step=ckpt.get("global_step", self.global_step),
            data_cycle=ckpt.get("data_cycle"),
            data_cycle_batch=ckpt.get("data_cycle_batch"),
        )

    def _handle_nan_recovery(self, epoch):
        """Detect and recover from NaN/Inf loss by loading last checkpoint."""
        loss_nan = self.loss is not None and not self.loss.isfinite()
        fitness_nan = self.fitness is not None and not np.isfinite(self.fitness)
        corrupted = RANK in {-1, 0} and (loss_nan or fitness_nan)
        reason = "Loss NaN/Inf" if loss_nan else "Fitness NaN/Inf"
        if RANK != -1:  # DDP: broadcast to all ranks
            broadcast_list = [corrupted if RANK == 0 else None]
            dist.broadcast_object_list(broadcast_list, 0)
            corrupted = broadcast_list[0]
        if not corrupted:
            return False
        if epoch == self.start_epoch:
            LOGGER.warning(f"{reason} detected but can not recover from last.pt...")
            return False  # Cannot recover on first epoch, let training continue
        if not self.last.exists():
            raise RuntimeError(f"{reason} detected but no valid last.pt is available for recovery")
        self.nan_recovery_attempts += 1
        if self.nan_recovery_attempts > 3:
            raise RuntimeError(f"Training failed: NaN persisted for {self.nan_recovery_attempts} epochs")
        LOGGER.warning(f"{reason} detected (attempt {self.nan_recovery_attempts}/3), recovering from last.pt...")
        self._model_train()  # set model to train mode before loading checkpoint to avoid inference tensor errors
        _, ckpt = load_checkpoint(self.last)
        ema = ckpt["ema"].float()
        ema_state = ema.state_dict()
        if not all(torch.isfinite(v).all() for v in ema_state.values() if isinstance(v, torch.Tensor)):
            raise RuntimeError(f"Checkpoint {self.last} is corrupted with NaN/Inf weights")
        model = unwrap_model(self.model)
        if hasattr(model, "student_model"):
            # Distillation: the EMA is stripped of the teacher (rebuilt from the distill_model path), so only the
            # student and projector are restored; loading them separately keeps a strict key match.
            model.student_model.load_state_dict(ema.student_model.state_dict())
            model.projector.load_state_dict(ema.projector.state_dict())
        else:
            model.load_state_dict(ema_state)  # Load EMA weights into model
        self._load_checkpoint_state(ckpt)  # Load optimizer/scaler/EMA/best_fitness
        del ckpt, ema, ema_state
        self.scheduler.last_epoch = epoch - 1
        return True

    def resume_training(self, ckpt):
        """Resume YOLO training from a given checkpoint."""
        if ckpt is None or not self.resume:
            return
        start_epoch = ckpt.get("epoch", -1) + 1
        assert 0 < start_epoch < self.epochs, (
            f"{self.args.model} training to {self.epochs} epochs is finished, nothing to resume.\n"
            f"Start a new training without resuming, i.e. 'yolo train model={self.args.model}'"
        )
        LOGGER.info(f"Resuming training {self.args.model} from epoch {start_epoch + 1} to {self.epochs} total epochs")
        self._load_checkpoint_state(ckpt)
        if ckpt.get("global_step") is None:
            self._restore_train_cycle_state(global_step=start_epoch * self.iters_per_epoch)

        model = unwrap_model(self.model)
        if getattr(getattr(model, "student_model", model).model[-1], "one2one_cv2", None) is not None:
            # Resume both head losses independently of the selected inference head.
            model.criterion = model.init_criterion()
            model.criterion.updates = start_epoch - 1
            model.criterion.update()
        self.start_epoch = start_epoch

    def _close_dataloader_mosaic(self):
        """Update dataloaders to stop using mosaic augmentation."""
        if hasattr(self.train_loader.dataset, "mosaic"):
            self.train_loader.dataset.mosaic = False
        if hasattr(self.train_loader.dataset, "close_mosaic"):
            LOGGER.info("Closing dataloader mosaic")
            self.train_loader.dataset.close_mosaic(hyp=copy(self.args))
        self._invalidate_train_cycle_iterator()

    @staticmethod
    def _resolve_auto_optimizer_name(iterations):
        """按预计迭代次数选择实际使用的优化器。"""
        return "MuSGD" if iterations > 10000 else "AdamW"

    def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
        """Construct an optimizer for the given model.

        Args:
            model (torch.nn.Module): The model for which to build an optimizer.
            name (str, optional): The name of the optimizer to use. If 'auto', the optimizer is selected based on the
                number of iterations.
            lr (float, optional): The learning rate for the optimizer.
            momentum (float, optional): The momentum factor for the optimizer.
            decay (float, optional): The weight decay for the optimizer.
            iterations (float, optional): The number of iterations, which determines the optimizer if name is 'auto'.

        Returns:
            (torch.optim.Optimizer): The constructed optimizer.

        Raises:
            NotImplementedError: If the optimizer name is not supported.
        """
        g = [{}, {}, {}, {}]  # optimizer parameter groups
        bn = tuple(v for k, v in nn.__dict__.items() if "Norm" in k)  # normalization layers, i.e. BatchNorm2d()
        optimizers = {"Adam", "Adamax", "AdamW", "NAdam", "RAdam", "RMSprop", "SGD", "MuSGD", "auto"}
        name = {x.lower(): x for x in optimizers}.get(str(name).lower(), str(name))
        if name == "auto":
            LOGGER.info(
                f"{colorstr('optimizer:')} 'optimizer=auto' found, "
                f"ignoring 'lr0={self.args.lr0}' and determining best 'optimizer' and 'lr0' automatically... "
            )
            nc = self.data.get("nc", 10)  # number of classes
            lr_fit = round(0.002 * 5 / (4 + nc), 6)  # lr0 fit equation to 6 decimal places
            name = self._resolve_auto_optimizer_name(iterations)
            lr, momentum = (0.01 if name == "MuSGD" else lr_fit), 0.9
            self.args.optimizer, self.args.lr0 = name, lr  # resume rebuilds this choice from train_args
            self.args.warmup_bias_lr = 0.0  # start bias warmup at zero

        use_muon = name == "MuSGD"
        for module_name, module in unwrap_model(model).named_modules():
            for param_name, param in module.named_parameters(recurse=False):
                fullname = f"{module_name}.{param_name}" if module_name else param_name
                if param.ndim in {2, 4} and use_muon:  # muon only orthogonalizes matrices and conv filters
                    g[3][fullname] = param  # muon params
                elif "bias" in fullname:  # bias (no decay)
                    g[2][fullname] = param
                elif isinstance(module, bn) or "logit_scale" in fullname:  # weight (no decay)
                    # ContrastiveHead and BNContrastiveHead included here with 'logit_scale'
                    g[1][fullname] = param
                else:  # weight (with decay)
                    g[0][fullname] = param
        if not use_muon:
            g = [x.values() for x in g[:3]]  # convert to list of params

        if name in {"Adam", "Adamax", "AdamW", "NAdam", "RAdam"}:
            optim_args = {"lr": lr, "betas": (momentum, 0.999), "weight_decay": 0.0}
        elif name == "RMSprop":
            optim_args = {"lr": lr, "momentum": momentum}
        elif name == "SGD" or name == "MuSGD":
            optim_args = {"lr": lr, "momentum": momentum, "nesterov": True}
        else:
            raise NotImplementedError(
                f"Optimizer '{name}' not found in list of available optimizers {optimizers}. "
                "Request support for additional optimizers at https://github.com/ultralytics/ultralytics."
            )

        num_params = [len(g[0]), len(g[1]), len(g[2])]  # number of param groups
        g[2] = {"params": g[2], **optim_args, "param_group": "bias"}
        g[0] = {"params": g[0], **optim_args, "weight_decay": decay, "param_group": "weight"}
        g[1] = {"params": g[1], **optim_args, "weight_decay": 0.0, "param_group": "bn"}
        muon, sgd = (0.2, 1.0)
        if use_muon:
            num_params[0] = len(g[3])  # update number of params
            g[3] = {"params": g[3], **optim_args, "weight_decay": decay, "use_muon": True, "param_group": "muon"}
            # higher lr for certain parameters in MuSGD when finetuning
            target = unwrap_model(model)
            head = getattr(target, "student_model", target).model[-1]
            heads = (getattr(head, "cv3", None), getattr(head, "one2one_cv3", None))
            boosted = {id(p) for m in heads if m for p in m.parameters()}
            g_ = []  # new param groups
            for x in g:
                p = x.pop("params")
                p1, p2 = [], []
                for k, v in p.items():
                    (p1 if id(v) in boosted or "proto.semseg" in k or "SemanticSegment" in k else p2).append(v)
                g_.extend([{"params": p1, **x, "lr": lr * 3}, {"params": p2, **x}])
            g = g_
        optimizer_cls = partial(MuSGD, muon=muon, sgd=sgd) if use_muon else getattr(optim, name)
        if IS_ASCEND and self.device.type == "npu" and USE_ASCEND_FUSED_OPTIMIZER is not False and not use_muon:
            import torch_npu

            fused_name = f"NpuFused{name}"
            fused_optimizer_cls = getattr(torch_npu.optim, fused_name, None)
            if fused_optimizer_cls is not None:
                optimizer_cls = fused_optimizer_cls
            elif USE_ASCEND_FUSED_OPTIMIZER is True:
                raise RuntimeError(f"USE_ASCEND_FUSED_OPTIMIZER=1 requires torch_npu.optim.{fused_name}.")
        # fused=True must go to the constructor: that is where Adam registers _step_supports_amp_scaling, which lets
        # GradScaler pass found_inf to the kernel instead of reading it back on the host. torch<2.5 fused kernels reject
        # grads whose strides differ from the param on size-1 dims, e.g. channels_last (C, 1, k, k) conv weights
        fused = {"fused": True} if name in {"Adam", "AdamW"} and TORCH_2_5 and next(model.parameters()).is_cuda else {}
        optimizer = optimizer_cls(params=g, **fused)

        LOGGER.info(
            f"{colorstr('optimizer:')} {type(optimizer).__name__}(lr={lr}, momentum={momentum}) with parameter groups "
            f"{num_params[1]} weight(decay=0.0), {num_params[0]} weight(decay={decay}), {num_params[2]} bias(decay=0.0)"
        )
        return optimizer


class MultiTrainer:
    """Fine-tune a single base model across a collection of datasets and aggregate per-dataset results.

    Used automatically by Model.train() when `data` is a list or tuple, allowing one base model to be benchmarked across
    many datasets (such as the RF100 collection) in a single call. The datasets are fine-tuned in series and the same
    base weights seed each run, so every run starts from an identical model. All output is grouped under one sweep
    directory (e.g. runs/detect/multitrain): each dataset gets its own run subdirectory, and the per-dataset and mean
    metrics are written to multitrain_results.json (for post-processing) alongside a multitrain_results.svg bar
    chart. The base model object is left unchanged; each dataset's fine-tuned weights live in its own run directory.

    Attributes:
        trainer (type[BaseTrainer] | None): Task trainer class for Python runs, or None for CLI subprocess runs.
        args (dict): Training arguments shared across datasets; its `data` key holds the dataset collection.
        model (torch.nn.Module): Base model whose weights seed each per-dataset fine-tune.
        callbacks (dict | None): Callbacks forwarded to each per-dataset trainer.
        trainers (list[SimpleNamespace]): Completed per-dataset run records.
        metrics (dict): Mapping of each run name (e.g. coco8, coco8-2) to its training-metrics dict from the checkpoint.
        mean_metrics (dict): Mean training metrics across successful datasets.
        save_dir (Path | None): Sweep directory holding the per-dataset runs and the results JSON/plot.

    Examples:
        Fine-tune one base model across several datasets and read back per-run metrics:
        >>> from ultralytics import YOLO
        >>> model = YOLO("yolo26n.pt")
        >>> results = model.train(data=["coco8.yaml", "african-wildlife.yaml"], epochs=10)
        >>> results["coco8"]["fitness"]  # final fitness on the coco8 run
    """

    def __init__(self, trainer, args, model, _callbacks: dict | None = None):
        """Initialize MultiTrainer with a task trainer class, shared training arguments, and the base model.

        Args:
            trainer (type[BaseTrainer] | None): Task trainer class to run once per dataset. None uses CLI subprocesses.
            args (dict): Training arguments; the `data` key holds the list/tuple of datasets to fine-tune on.
            model (torch.nn.Module): Base model whose weights seed each per-dataset fine-tune.
            _callbacks (dict, optional): Callback functions forwarded to each per-dataset trainer.
        """
        self.trainer = trainer
        self.args = args
        self.model = model
        self.callbacks = _callbacks
        self.trainers = []
        self.metrics = {}
        self.mean_metrics = {}
        self.save_dir = None

    def train(self):
        """Fine-tune the base model on each dataset in series and return a {dataset: metrics} mapping."""
        from types import SimpleNamespace

        from ultralytics.utils.patches import torch_load, torch_save

        datasets = self.args["data"]
        # Group every per-dataset run and the summary plot under one sweep directory, e.g. runs/detect/multitrain
        sweep = SimpleNamespace(
            project=self.args.get("project"),
            task=self.args.get("task"),
            mode="train",
            exist_ok=self.args.get("exist_ok", False),
        )
        self.save_dir = get_save_dir(sweep, name="multitrain")
        self.save_dir.mkdir(parents=True, exist_ok=True)
        model_name = Path(str(self.args.get("model") or "multitrain_base")).stem
        base_model = self.save_dir / f"{model_name}.pt" if self.trainer is None else None
        if base_model:
            state = qat_state(self.model)
            model = deepcopy(self.model).half()
            strip_qat(model)
            torch_save({"model": model, "modelopt": state, "train_args": getattr(self.model, "args", {})}, base_model)
        try:
            for i, data in enumerate(datasets):
                LOGGER.info(
                    f"\n{colorstr('blue', 'bold', f'MultiTrainer {i + 1}/{len(datasets)}:')} fine-tuning on {data}"
                )
                path = Path(str(data))
                parent = path.parent.name
                name = Path(os.path.abspath(path.parent)).name if path.stem == "data" and parent else path.stem
                run_name = name
                try:
                    overrides = {
                        **self.args,
                        "data": data,
                        "project": str(self.save_dir),  # nest per-dataset runs inside the sweep directory
                        "name": name,
                        "resume": False,
                    }
                    run = SimpleNamespace(
                        project=overrides["project"],
                        name=overrides["name"],
                        task=overrides.get("task"),
                        mode="train",
                        exist_ok=overrides.get("exist_ok", False),
                        save_dir=None,
                    )
                    save_dir = get_save_dir(run)
                    save_dir.mkdir(parents=True, exist_ok=True)
                    run_name = save_dir.name
                    overrides["save_dir"] = str(save_dir)
                    if self.trainer is None:
                        overrides["model"] = str(base_model)
                        overrides.pop("cfg", None)  # already merged here; the CLI would re-apply the file
                        subprocess.run(
                            [
                                *_YOLO_CLI_COMMAND,
                                "train",
                                *(f"{k}={v}" for k, v in overrides.items()),
                            ],
                            check=True,
                        )
                    else:
                        trainer = self.trainer(overrides=overrides, _callbacks=self.callbacks)
                        pretrained = overrides.get("pretrained", True)
                        weights = None if pretrained is False else self.model
                        if isinstance(pretrained, (str, Path)):
                            weights, _ = load_checkpoint(pretrained)
                        trainer.model = trainer.get_model(weights=weights, cfg=self.model.yaml)
                        trainer.train()
                    best, last = save_dir / "weights" / "best.pt", save_dir / "weights" / "last.pt"
                    ckpt = best if best.exists() else last
                    metrics = None
                    if self.trainer is not None:
                        metrics = getattr(getattr(trainer, "validator", None), "metrics", None)
                        if metrics is not None:
                            metrics = metrics.results_dict
                    self.metrics[run_name] = metrics or (torch_load(ckpt)["train_metrics"] if ckpt.exists() else None)
                    self.trainers.append(SimpleNamespace(save_dir=save_dir, best=best, last=last))
                except Exception as e:  # one bad dataset should not abort the whole sweep
                    LOGGER.error(f"MultiTrainer: fine-tuning on {data} failed, skipping: {e}")
                    self.metrics[run_name] = None
        finally:
            if base_model:
                base_model.unlink(missing_ok=True)
        if RANK in {-1, 0} and self.trainers:
            self.save_dir.mkdir(parents=True, exist_ok=True)
            self.save_results()  # JSON of per-dataset + mean metrics for programmatic post-processing
            if self.args.get("plots", True):
                self.plot_results()
        return self.metrics

    def save_results(self):
        """Write per-dataset and mean metrics to multitrain_results.json for programmatic post-processing."""
        import json

        results = {run: ({k: float(v) for k, v in m.items()} if m else None) for run, m in self.metrics.items()}
        valid = [m for m in results.values() if m]
        keys = {k for m in valid for k in m}
        self.mean_metrics = {k: sum(m[k] for m in valid if k in m) / sum(k in m for m in valid) for k in keys}
        file = self.save_dir / "multitrain_results.json"
        with open(file, "w", encoding="utf-8") as f:
            json.dump({"results": results, "mean": self.mean_metrics}, f, indent=2)
        LOGGER.info(f"MultiTrainer results saved to {colorstr('bold', file)}")
        return file

    def plot_results(self):
        """Save a cross-dataset bar chart of the per-dataset metric with the mean across all datasets."""
        from ultralytics.cfg import TASK2METRIC
        from ultralytics.utils.plotting import plot_multitrain_results

        key = TASK2METRIC.get(self.args.get("task"))
        scores = {run: float(m.get(key, m.get("fitness", 0.0))) for run, m in self.metrics.items() if m}
        if not scores:
            return None
        fname = plot_multitrain_results(scores, key=key or "fitness", save_dir=self.save_dir)
        LOGGER.info(f"MultiTrainer results saved to {colorstr('bold', fname)}")
        return fname
