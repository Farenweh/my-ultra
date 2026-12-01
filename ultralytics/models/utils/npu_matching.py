# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""昇腾检测训练中按有效目标回传代价、逐层独立求解矩形匹配。"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from ultralytics.utils.ops import linear_sum_assignment


@lru_cache(maxsize=16)
def _cost_kernel(device):
    if "910B2" in torch.npu.get_device_name(device):
        try:
            from .detr_match_triton import packed_cost
        except ImportError:
            return None
        return packed_cost
    return None


def fused_denoising_boxes(targets, bits, part, scale):
    if _cost_kernel(targets.device) is None:
        return None
    from .detr_match_triton import perturb_boxes

    return perturb_boxes(targets, bits, part, scale)


@lru_cache(maxsize=1)
def _native_solver():
    # 保留无 SciPy 环境下 NumPy 对等价最优解的选择顺序。
    try:
        from mmcv import _ext
        from mmcv.ops import batched_linear_assignment
        from scipy.optimize import linear_sum_assignment as scipy_solver
    except ImportError:
        return None
    return batched_linear_assignment if scipy_solver is not None and hasattr(_ext, "batched_linear_assignment") else None


@lru_cache(maxsize=1)
def _solver_pool(pid, workers):
    """派生的训练进程独立创建线程。"""
    return ThreadPoolExecutor(max_workers=workers, thread_name_prefix="检测匹配")


def _solve_images(costs, groups, lengths, pin_memory):
    """逐图调用当前的求解后端，大批量时分块并行，各线程写入独立区间。"""
    layers, _, _ = costs.shape
    batch = len(groups)
    ends = np.cumsum([0, *lengths])
    offsets = np.cumsum([0, *groups])
    indices = torch.empty((layers, 3, int(ends[-1])), dtype=torch.long, device="cpu", pin_memory=pin_memory)
    host = indices.numpy()
    host[:, 0] = np.repeat(np.arange(batch), lengths)
    matrices = costs.numpy()

    def solve_range(begin, end):
        for task in range(begin, end):
            layer, image = divmod(task, batch)
            if lengths[image]:
                gt_begin, gt_end = offsets[image : image + 2]
                start, stop = ends[image : image + 2]
                queries, targets = linear_sum_assignment(matrices[layer, gt_begin:gt_end].T)
                host[layer, 1, start:stop] = queries
                host[layer, 2, start:stop] = targets + gt_begin

    tasks = layers * batch
    workers = min(4, len(os.sched_getaffinity(0))) if hasattr(os, "sched_getaffinity") else 1
    if workers > 1 and tasks >= 2 * workers and matrices.size >= 100_000:
        pool = _solver_pool(os.getpid(), workers)
        size = (tasks + workers - 1) // workers
        jobs = [pool.submit(solve_range, start, min(start + size, tasks)) for start in range(0, tasks, size)]
        for job in jobs:
            job.result()
    else:
        solve_range(0, tasks)
    return indices


@lru_cache(maxsize=16)
def _assignment_stream(device, pid):
    return torch.npu.Stream(device=device)


@dataclass
class QueuedIndices:
    """持有锁页缓冲。设备读取索引前等待上传，主机在调用结束或模型反向前检查求解。"""

    indices: torch.Tensor
    completed: object
    costs: torch.Tensor | None
    host_indices: torch.Tensor | None
    status: torch.Tensor
    checked: bool = False

    def wait_on(self, device):
        stream = torch.npu.current_stream(device)
        self.completed.wait(stream)
        self.indices.record_stream(stream)
        return self.indices

    def check(self):
        if self.checked:
            return
        self.completed.synchronize()
        if self.status.item():
            raise RuntimeError("矩形匹配求解失败，代价含非法值或没有可行的完整匹配")
        self.checked = True
        self.costs = self.host_indices = None


_step_checks = ContextVar("npu_assignment_step_checks", default=None)


@contextmanager
def checked_training_step():
    """训练步退出前检查全部求解。单独调用 matcher 或损失时仍在返回前报错。"""
    checks = []
    token = _step_checks.set(checks)
    try:
        yield
    finally:
        try:
            for queued in checks:
                queued.check()
        finally:
            _step_checks.reset(token)


class _CheckBeforeModelBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, queued, *predictions):
        ctx.queued = queued
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(*(value for value in predictions if not value.requires_grad))
        return predictions

    @staticmethod
    def backward(ctx, *gradients):
        # 损失反向已下发，在梯度进入检测模型的任意预测分支前报告求解失败。
        ctx.queued.check()
        return None, *gradients


def checked_predictions(queued, *predictions):
    checks = _step_checks.get()
    if queued is None or checks is None or not torch.is_grad_enabled() or not any(x.requires_grad for x in predictions):
        return None
    checks.append(queued)
    return _CheckBeforeModelBackward.apply(queued, *predictions)


@dataclass
class PendingAssignment:
    """独占回传缓冲，等到当前流完成复制后才允许求解器读取。"""

    costs: torch.Tensor
    ready: object
    groups: tuple[int, ...]

    def queue_indices(self, device):
        if (
            self.ready is None
            or _native_solver() is None
            or getattr(torch.npu, "is_current_stream_capturing", lambda: True)()
        ):
            return None
        from mmcv import _ext
        enqueue = getattr(_ext, "_enqueue_batched_linear_assignment", None)
        if enqueue is None:
            return None
        layers, _, queries = self.costs.shape
        matches = sum(min(count, queries) for count in self.groups)
        host = torch.empty((layers, 3, matches), device="cpu", dtype=torch.long, pin_memory=True)
        status = torch.full((1,), -1, device="cpu", dtype=torch.long, pin_memory=True)
        stream = _assignment_stream(device, os.getpid())
        completed = torch.npu.Event()
        with torch.npu.stream(stream):
            self.ready.wait(stream)
            if not enqueue(self.costs, self.groups, host, status):
                return None
            try:
                result = host.to(device, non_blocking=True)
                completed.record(stream)
                result = QueuedIndices(result, completed, self.costs, host, status)
            except BaseException:
                stream.synchronize()
                raise
        return result

    def solve(self, packed: bool):
        layers, total, queries = self.costs.shape
        lengths = [min(count, queries) for count in self.groups]
        if self.ready is not None:
            self.ready.synchronize()
        if not total or not queries:
            indices = torch.empty((layers, 3, 0), dtype=torch.long, device="cpu", pin_memory=packed)
        elif (solver := _native_solver()) is not None:
            indices = solver(self.costs, self.groups, pin_memory=packed)
        else:
            indices = _solve_images(self.costs, self.groups, lengths, packed)
        if packed:
            return indices
        return [list(zip(src.split(lengths), dst.split(lengths))) for _, src, dst in indices]


@torch.no_grad()
def start_assignment(matcher, boxes, scores, targets, labels, groups):
    """接受任意层数、图片数和逐图目标数，各层共享 GT，索引相对于同一组 GT。"""
    build = _cost_kernel(boxes.device)
    if build is None or scores.ndim != 4 or any(t.device != boxes.device for t in (scores, targets, labels)):
        return None
    layers, batch, queries, classes = scores.shape
    if (
        boxes.shape != (layers, batch, queries, 4)
        or targets.ndim != 2
        or targets.shape[1] != 4
        or labels.shape != targets.shape[:1]
        or len(groups) != batch
        or any(count < 0 for count in groups)
        or sum(groups) != len(targets)
        or not classes
    ):
        return None
    if not len(targets) or not queries:
        return PendingAssignment(torch.empty((layers, len(targets), queries), device="cpu"), None, tuple(groups))
    cost = build(matcher, boxes, scores, targets, labels, groups)
    if cost is None:
        return None
    host = torch.empty_like(cost, device="cpu", pin_memory=True)
    host.copy_(cost, non_blocking=True)
    event = torch.npu.Event()
    event.record(torch.npu.current_stream(boxes.device))
    return PendingAssignment(host, event, tuple(groups))
