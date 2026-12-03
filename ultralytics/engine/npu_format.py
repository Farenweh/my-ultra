# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""在正式优化器和 DDP 建立前，按当前训练负载选择昇腾存储格式。"""

import gc
import hashlib
import itertools
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from copy import copy, deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist

from ultralytics import __version__
from ultralytics.utils import GIT, LOGGER, ROOT
from ultralytics.utils.checks import check_amp
from ultralytics.utils.torch_utils import ModelEMA, _get_distributed_store, autocast, unwrap_model


_FORMAT_CACHE_DIR = ROOT.parent / ".cache" / "npu_format"
_FORMAT_CACHE_VERSION = 2


def supports_batched_grad_copy(device):
    """检查 DDP 能否在当前格式配置下双向复制梯度，包括物理分块的梯度。"""
    import torch_npu

    if torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") != b"enable":
        return True
    with torch.no_grad():
        plain = torch.zeros((1, 3, 2, 2), device=device, dtype=torch.float32)
        try:
            blocked = torch_npu.npu_format_cast(plain, 3)  # NC1HWC0
            if torch_npu.get_npu_format(blocked) != 3:
                return False
            torch._foreach_copy_([plain], [blocked])
            torch._foreach_copy_([blocked], [plain])
        except RuntimeError as error:
            message = str(error).lower()
            if "format" in message and ("not support" in message or "unsupported" in message):
                return False
            raise
    return True


def configure_internal_format(device, world_size):
    """在每次训练启动时读取覆盖值，返回本次是否需要测速。"""
    value = os.getenv("USE_ASCEND_INTERNAL_FORMAT")
    on = value == "1"
    off = value is not None and not on  # 沿用分支既有的环境变量解析规则
    if world_size > 1:
        # 某个 rank 有显式设置时所有 rank 均遵从；不同节点的冲突配置必须同时报错。
        flags = torch.tensor([off, on], dtype=torch.int32, device=device)
        dist.all_reduce(flags, op=dist.ReduceOp.MAX)
        off, on = flags.tolist()
    if off and on:
        raise ValueError("各 rank 的 USE_ASCEND_INTERNAL_FORMAT 设置冲突，请统一为 0 或 1。")
    torch.npu.config.allow_internal_format = not off
    if off or on:
        LOGGER.info(f"昇腾私有格式由 USE_ASCEND_INTERNAL_FORMAT={int(on)} 指定，跳过测速")
    return not (off or on)


@contextmanager
def _preserve_rng(device):
    """每个候选从同一随机状态出发，并恢复正式训练的随机序列。"""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[device.index], device_type="npu"):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def _sample_batch(loader, seed):
    """用独立的 worker 和生成器取一个完整批次，隔离增强状态和正式采样器。"""
    generator = torch.Generator().manual_seed(seed)
    if not len(loader):
        raise ValueError("训练加载器没有可用批次")
    # 复制采样器及其随机状态，复用数据集，保留分片、矩形分组和不足整批的行为。
    sampler = deepcopy(loader.batch_sampler, {id(loader.dataset): loader.dataset})
    indices = next(iter(sampler))
    (batch,) = torch.utils.data.DataLoader(
        loader.dataset,
        batch_sampler=[indices],
        collate_fn=loader.collate_fn,
        num_workers=1,
        generator=generator,
        worker_init_fn=loader.worker_init_fn,
    )
    return batch


_probe_runs = itertools.count()


@contextmanager
def _monitor_probe(trainer):
    """让进度监测独立于训练进程的 Python GIL、NPU 队列和 HCCL 通信组。"""
    if trainer.world_size <= 1:
        yield
        return
    rank = dist.get_rank()
    try:
        timeout = float(os.getenv("ULTRALYTICS_NPU_FORMAT_TIMEOUT", "300"))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError
    except ValueError:
        timeout = 300
        LOGGER.warning("ULTRALYTICS_NPU_FORMAT_TIMEOUT 应为正的秒数，采用默认值 300 秒")
    script = Path(__file__).with_name("_npu_format_watchdog.py")
    # -I -S 避免监测进程载入训练脚本、site 定制或加速器运行时。
    with subprocess.Popen(
        [sys.executable, "-I", "-S", str(script), str(os.getpid()), str(rank), str(timeout)],
        stdin=subprocess.PIPE,
        bufsize=0,
    ) as watcher:
        try:
            trainer._format_progress = watcher.stdin
            trainer._format_store = dist.PrefixStore(
                f"ultralytics/npu_format/{next(_probe_runs)}", _get_distributed_store()
            )
            trainer._format_votes = itertools.count()
            yield
        finally:
            for name in ("_format_progress", "_format_store", "_format_votes"):
                trainer.__dict__.pop(name, None)
            # 显式完成标记也适用于 fork 出的数据 worker 持有管道副本的情况。
            try:
                watcher.stdin.write(b"\0")
            except BrokenPipeError:
                pass


def _progress(trainer, phase):
    stream = getattr(trainer, "_format_progress", None)
    if stream is not None:
        mode = getattr(trainer, "_format_candidate", "准备")
        stream.write(f"{mode} / {phase}\n".encode())


@contextmanager
def _local_phase(trainer):
    """用 CPU store 汇总本地错误，失效的 NPU 队列也能向全部 rank 报告失败。"""
    if trainer.world_size <= 1:
        yield
        return
    failure = None
    message = ""
    try:
        yield
    except Exception as error:
        failure = error
        message = f"{type(error).__name__}: {error}"
    stage = next(trainer._format_votes)
    store = trainer._format_store
    keys = [f"{stage}/{rank}" for rank in range(trainer.world_size)]
    store.set(keys[dist.get_rank()], message)
    for rank, reason in enumerate(store.multi_get(keys)):
        if reason:
            raise RuntimeError(f"rank {rank}：{reason.decode(errors='replace')}") from failure


def _format_cache_key(trainer, iterations, weight_decay):
    """记录影响测速的模型结构、本地训练负载和运行时配置。"""
    import torch_npu

    model = unwrap_model(trainer.model)
    loader = trainer.train_loader
    if not len(loader):
        return ""
    # 测速只重放第一批。分片取样不满一批时，以实际样本数为准。
    batch_size = min(loader.batch_size, len(loader.sampler))
    batch_shapes = getattr(loader.dataset, "batch_shapes", None)
    get_cann_version = getattr(torch.npu, "get_cann_version", None)
    get_task_queue_enable = getattr(torch.npu, "get_task_queue_enable", None)
    device_id = trainer.device.index
    if device_id is None:
        device_id = torch.npu.current_device()
    visible_devices = os.getenv("ASCEND_RT_VISIBLE_DEVICES")
    if visible_devices is not None:
        # 多卡通信依赖实际选中的设备，扩大可见列表本身无需重测。
        device_id = int(visible_devices.split(",")[device_id])
    optimizer_name = str(trainer.args.optimizer).lower()
    if optimizer_name == "auto":
        optimizer_name = trainer._resolve_auto_optimizer_name(iterations).lower()
    excluded_args = {
        "model", "pretrained", "resume", "project", "name", "save_dir", "exist_ok",
        "data", "fraction", "seed", "drop_last", "epochs", "time", "iters_per_epoch", "nbs",
        "amp", "optimizer", "weight_decay", "device",
    }
    config = {
        "version": _FORMAT_CACHE_VERSION,
        "code": (__version__, GIT.commit),
        "runtime": (
            torch.__version__,
            torch.version.git_version,
            torch_npu.__version__,
            getattr(getattr(torch_npu, "version", None), "git_version", None),
            get_cann_version() if get_cann_version else None,
            get_task_queue_enable() if get_task_queue_enable else None,
        ),
        "device": (
            torch.npu.get_device_name(trainer.device),
            device_id,
            trainer.world_size,
            getattr(trainer, "local_world_size", trainer.world_size),
        ),
        "env": {
            key: value
            for key, value in os.environ.items()
            if key.startswith(("USE_ASCEND_", "USE_BATCHED_", "ULTRALYTICS_DDP_", "HCCL_", "TORCH_HCCL_"))
            or key in {"ASCEND_LAUNCH_BLOCKING", "PYTORCH_NPU_ALLOC_CONF", "TASK_QUEUE_ENABLE"}
        },
        "trainer": (type(trainer).__module__, type(trainer).__qualname__),
        "args": {key: value for key, value in vars(trainer.args).items() if key not in excluded_args},
        "architecture": getattr(model, "yaml", None),
        "modules": [
            (name, type(layer).__module__, type(layer).__qualname__, layer.extra_repr())
            for name, layer in model.named_modules()
        ],
        "parameters": [(name, tuple(p.shape), str(p.dtype), p.requires_grad) for name, p in model.named_parameters()],
        "buffers": [(name, tuple(b.shape), str(b.dtype)) for name, b in model.named_buffers()],
        "batch_size": batch_size,
        "rect_shapes": np.unique(batch_shapes, axis=0).tolist() if batch_shapes is not None else None,
        # 标准训练入口根据实际 AMP 精度启用 GradScaler。
        "amp": str(trainer.amp_dtype) if trainer.amp_enabled else None,
        "accumulate": trainer.accumulate,
        "optimizer": (optimizer_name, weight_decay != 0),
    }
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()


def _read_format_cache(path):
    """仅接受两种格式都具有有限、正计时的缓存记录。"""
    try:
        times = json.loads(path.read_text(encoding="utf-8"))
        closed, opened = times["closed_seconds"], times["open_seconds"]
        if all(type(value) in {float, int} and math.isfinite(value) and value > 0 for value in (closed, opened)):
            return closed, opened
        raise ValueError("缓存计时无效")
    except FileNotFoundError:
        return None
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        LOGGER.warning(f"昇腾私有格式测速缓存读取失败，将重新测速：{error}")
        return None


def _write_format_cache(path, times):
    """每个配置独立存档，原子替换让并发读取只看到完整记录。"""
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            json.dump({"closed_seconds": times[0], "open_seconds": times[1]}, file)
        temporary.replace(path)
        temporary = None
    except OSError as error:
        LOGGER.warning(f"昇腾私有格式测速缓存写入失败：{error}")
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError as error:
                LOGGER.warning(f"昇腾私有格式测速临时文件清理失败：{error}")


def _lookup_format_cache(trainer, iterations, weight_decay):
    """多卡汇总所有 rank 的配置，仅由 rank 0 读写缓存并发布结果。"""
    try:
        key = _format_cache_key(trainer, iterations, weight_decay)
    except Exception as error:
        LOGGER.warning(f"无法生成昇腾私有格式测速缓存键，将重新测速：{error}")
        key = ""

    store = None
    if trainer.world_size > 1:
        rank = dist.get_rank()
        store = trainer._format_store
        keys = [f"cache/key/{index}" for index in range(trainer.world_size)]
        store.set(keys[rank], key)
        if rank != 0:
            return None, json.loads(store.get("cache/result"))
        fingerprints = store.multi_get(keys)
        key = hashlib.sha256(b"".join(fingerprints)).hexdigest() if all(fingerprints) else ""
    path = _FORMAT_CACHE_DIR / f"{key}.json" if key else None
    times = _read_format_cache(path) if path else None
    if store is not None:
        store.set("cache/result", json.dumps(times))
    return path, times


def _backward(probe, batch, do_step):
    """以正式训练的损失缩放和梯度同步策略运行一个微步。"""
    with probe._gradient_sync_context(do_step):
        with autocast(probe.amp_enabled, device="npu", dtype=probe.amp_dtype):
            loss, _ = probe._model_forward(batch.copy())
            loss = loss.sum() * probe._get_ddp_loss_scale()
        probe.scaler.scale(loss).backward()
    return loss.detach()


def _measure_ddp_cycles(probe, batch):
    """在完整梯度累积窗口上计时，取各窗口最慢 rank 的耗时。"""
    accumulate = probe.accumulate
    warmup = math.ceil(4 / accumulate)
    measured = max(3, math.ceil(5 / accumulate))
    times = []
    torch.npu.synchronize(probe.device)
    for cycle in range(warmup + measured):
        _progress(probe, f"窗口 {cycle + 1} 对齐")
        dist.barrier()
        torch.npu.synchronize(probe.device)
        start = time.perf_counter()
        for micro in range(accumulate):
            _progress(probe, f"窗口 {cycle + 1} 微步 {micro + 1} 前反向及 DDP 通信")
            loss = _backward(probe, batch, do_step=micro + 1 == accumulate)
        _progress(probe, f"窗口 {cycle + 1} 优化器更新及设备同步")
        probe.optimizer_step()
        torch.npu.synchronize(probe.device)
        if cycle >= warmup:
            times.append((time.perf_counter() - start) / accumulate)
    durations = torch.tensor(times, dtype=torch.float32, device=probe.device)
    dist.all_reduce(durations, op=dist.ReduceOp.MAX)
    return statistics.median(durations.tolist()), loss


def _measure_single(probe, batch):
    """单卡按梯度累积次数摊分优化器和 EMA 的耗时。"""
    times = []
    for step in range(9):
        torch.npu.synchronize(probe.device)
        start = time.perf_counter()
        loss = _backward(probe, batch, do_step=True)
        if probe.accumulate > 1:
            torch.npu.synchronize(probe.device)
        backward_end = time.perf_counter()
        probe.optimizer_step()
        torch.npu.synchronize(probe.device)
        end = time.perf_counter()
        if step >= 4:
            times.append(backward_end - start + (end - backward_end) / probe.accumulate)
    return statistics.median(times), loss


def _measure(trainer, raw_batch, enabled, iterations, weight_decay):
    """在临时模型、优化器及 EMA 上复现正式训练的设备布局和并行策略。"""
    import torch_npu

    with _local_phase(trainer):
        torch.npu.config.allow_internal_format = enabled
        probe = copy(trainer)
        probe.args = copy(trainer.args)  # optimizer=auto 会回写训练参数
        probe.model = deepcopy(trainer.model).to(probe.device)
        if not enabled and probe.amp_enabled and (trainer.world_size <= 1 or dist.get_rank() == 0):
            with _preserve_rng(probe.device):
                if not check_amp(probe.model, probe.amp_dtype):
                    raise ValueError("当前精度的 AMP 检查未通过")
        probe.optimizer = probe.build_optimizer(
            probe.model,
            name=probe.args.optimizer,
            lr=probe.args.lr0,
            momentum=probe.args.momentum,
            decay=weight_decay,
            iterations=iterations,
        )
        probe.scaler = torch_npu.npu.amp.GradScaler(enabled=trainer.scaler.is_enabled(), init_scale=1.0)
    _progress(probe, "构建 DDP")
    probe._wrap_ddp()
    with _local_phase(trainer):
        probe.set_class_weights()
        probe.ema = ModelEMA(probe.model, batch_scale=probe._ema_batch_scale())
        probe._model_train()
        with autocast(probe.amp_enabled, device="npu", dtype=probe.amp_dtype):
            batch = probe.preprocess_batch(deepcopy(raw_batch))
    if probe.world_size > 1:
        duration, loss = _measure_ddp_cycles(probe, batch)
    else:
        duration, loss = _measure_single(probe, batch)
    with _local_phase(trainer):
        if not torch.isfinite(loss).item() or probe.scaler.get_scale() < 1.0:
            raise ValueError("测速期间损失或梯度出现非有限值")
    return duration


def _benchmark(trainer, iterations, weight_decay):
    _progress(trainer, "各 rank 取样")
    with _local_phase(trainer):
        batch = _sample_batch(trainer.train_loader, trainer.args.seed)
        size = len(batch["img"])
    LOGGER.info(f"昇腾私有格式测速：每卡 batch={size}，输入形状={tuple(batch['img'].shape)}")
    if trainer.world_size > 1:
        LOGGER.info(f"使用 {trainer.world_size} 个 DDP rank，每 {trainer.accumulate} 个微步执行一次优化器更新")
    times = {}
    for enabled in (False, True):
        mode = trainer._format_candidate = "开启" if enabled else "关闭"
        try:
            _progress(trainer, "准备候选模型和优化器")
            with _preserve_rng(trainer.device):
                duration = _measure(trainer, batch, enabled, iterations, weight_decay)
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError("测速耗时无效")
            times[enabled] = duration
            LOGGER.info(f"昇腾私有格式{mode}：{duration * 1000:.2f} ms/训练微步")
            _progress(trainer, "释放候选资源")
            gc.collect()
            torch.npu.empty_cache()
        except Exception as error:
            raise RuntimeError(f"{mode}私有格式的候选失败：{error}") from error
        finally:
            del trainer._format_candidate
    return times[False], times[True]


def select_internal_format(trainer, iterations, weight_decay):
    """复用同配置的全局计时，缓存未命中时各 rank 使用本地训练分片测速。"""
    with _monitor_probe(trainer):
        _select_internal_format(trainer, iterations, weight_decay)


def _select_internal_format(trainer, iterations, weight_decay):
    start = time.perf_counter()
    try:
        _progress(trainer, "查找测速缓存")
        cache_path, times = _lookup_format_cache(trainer, iterations, weight_decay)
        cached = times is not None
        with _local_phase(trainer):
            trainer.model.cpu()
        if not cached:
            with _preserve_rng(trainer.device):
                times = _benchmark(trainer, iterations, weight_decay)
        # 关闭需节省超过 2% 的时间，避免微小的计时波动改变原默认值。
        closed, opened = times
        enabled = closed >= 0.98 * opened
        _progress(trainer, "放置正式训练权重")
        with _local_phase(trainer):
            torch.npu.config.allow_internal_format = enabled
            trainer.model = trainer.model.to(trainer.device)
        if not cached and cache_path is not None:
            _write_format_cache(cache_path, times)
    except Exception as error:
        LOGGER.error(f"昇腾私有格式测速失败，终止训练：{error}")
        if trainer.world_size > 1:
            # 测速失败后设备同步或 collective 可能阻塞，先关闭通信组再交给训练器清理。
            try:
                _progress(trainer, "发生错误，终止 HCCL 通信组")
                backend = dist.group.WORLD._get_backend(trainer.device)
                backend.abort_hccl_comm("昇腾格式 DDP 测速失败")
                dist.destroy_process_group()
            except Exception as cleanup_error:
                # 通信组仍可能存活，常规 trainer 清理会在同一组上再次执行 barrier。
                LOGGER.error(f"测速异常后无法关闭 HCCL 通信组，立即退出此 rank：{cleanup_error}")
                os._exit(1)
        raise
    mode = "开启" if enabled else "关闭"
    if cached:
        LOGGER.info(
            f"昇腾私有格式测速缓存命中：选择{mode}（关闭 {closed * 1000:.2f} / 开启 {opened * 1000:.2f} ms/训练微步）"
        )
    else:
        elapsed = time.perf_counter() - start
        LOGGER.info(f"昇腾私有格式自动选择：{mode}，启动测速耗时 {elapsed:.1f} 秒")
