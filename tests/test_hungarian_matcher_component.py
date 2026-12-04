from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from ultralytics.models.utils.ops import HungarianMatcher
from ultralytics.utils.metrics import bbox_iou


def reference_hungarian_matcher(
    matcher: HungarianMatcher,
    pred_bboxes: torch.Tensor,
    pred_scores: torch.Tensor,
    gt_bboxes: torch.Tensor,
    gt_cls: torch.Tensor,
    gt_groups: list[int],
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    bs, nq, nc = pred_scores.shape

    if sum(gt_groups) == 0:
        return [(torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long)) for _ in range(bs)]

    pred_scores = pred_scores.detach().view(-1, nc)
    pred_scores = pred_scores.sigmoid() if matcher.use_fl else F.softmax(pred_scores, dim=-1)
    pred_bboxes = pred_bboxes.detach().view(-1, 4)

    pred_scores = pred_scores[:, gt_cls]
    if matcher.use_fl:
        neg_cost_class = (1 - matcher.alpha) * (pred_scores**matcher.gamma) * (-(1 - pred_scores + 1e-8).log())
        pos_cost_class = matcher.alpha * ((1 - pred_scores) ** matcher.gamma) * (-(pred_scores + 1e-8).log())
        cost_class = pos_cost_class - neg_cost_class
    else:
        cost_class = -pred_scores

    cost_bbox = (pred_bboxes.unsqueeze(1) - gt_bboxes.unsqueeze(0)).abs().sum(-1)
    cost_giou = 1.0 - bbox_iou(pred_bboxes.unsqueeze(1), gt_bboxes.unsqueeze(0), xywh=True, GIoU=True).squeeze(-1)
    cost = (
        matcher.cost_gain["class"] * cost_class
        + matcher.cost_gain["bbox"] * cost_bbox
        + matcher.cost_gain["giou"] * cost_giou
    )
    cost[cost.isnan() | cost.isinf()] = 0.0

    cost_np = cost.view(bs, nq, -1).cpu().numpy()
    gt_groups_np = np.asarray(gt_groups, dtype=np.int64)
    gt_offsets_np = np.zeros(bs, dtype=np.int64)
    if bs > 1:
        gt_offsets_np[1:] = np.cumsum(gt_groups_np[:-1], dtype=np.int64)

    indices = []
    for bi in range(bs):
        start = int(gt_offsets_np[bi])
        end = start + int(gt_groups_np[bi])
        if end == start:
            empty = np.empty(0, dtype=np.int64)
            indices.append((empty, empty))
        else:
            indices.append(linear_sum_assignment(cost_np[bi, :, start:end]))

    match_lengths = [len(src_idx) for src_idx, _ in indices]
    total_matches = sum(match_lengths)
    if total_matches == 0:
        return [(torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long)) for _ in range(bs)]

    src_np = np.concatenate([src_idx.astype(np.int64, copy=False) for src_idx, _ in indices], axis=0)
    dst_np = np.concatenate(
        [(dst_idx.astype(np.int64, copy=False) + gt_offsets_np[bi]) for bi, (_, dst_idx) in enumerate(indices)],
        axis=0,
    )
    src_all = torch.from_numpy(src_np)
    dst_all = torch.from_numpy(dst_np)
    return list(zip(src_all.split(match_lengths), dst_all.split(match_lengths)))


@torch.no_grad()
def test_hungarian_matcher_matches_reference_focal():
    torch.manual_seed(0)
    matcher = HungarianMatcher(cost_gain={"class": 2, "bbox": 5, "giou": 2}, use_fl=True)
    bs, nq, nc = 3, 32, 10
    gt_groups = [4, 0, 3]
    total_gt = sum(gt_groups)

    pred_bboxes = torch.rand(bs, nq, 4)
    pred_scores = torch.randn(bs, nq, nc)
    gt_bboxes = torch.rand(total_gt, 4)
    gt_cls = torch.randint(0, nc, (total_gt,), dtype=torch.long)

    expected = reference_hungarian_matcher(matcher, pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups)
    actual = matcher(pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups)

    assert len(expected) == len(actual)
    assert all(torch.equal(src_a, src_b) and torch.equal(dst_a, dst_b) for (src_a, dst_a), (src_b, dst_b) in zip(expected, actual))


@torch.no_grad()
def test_hungarian_matcher_matches_reference_softmax():
    torch.manual_seed(1)
    matcher = HungarianMatcher(cost_gain={"class": 2, "bbox": 5, "giou": 2}, use_fl=False)
    bs, nq, nc = 2, 24, 6
    gt_groups = [2, 5]
    total_gt = sum(gt_groups)

    pred_bboxes = torch.rand(bs, nq, 4)
    pred_scores = torch.randn(bs, nq, nc)
    gt_bboxes = torch.rand(total_gt, 4)
    gt_cls = torch.randint(0, nc, (total_gt,), dtype=torch.long)

    expected = reference_hungarian_matcher(matcher, pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups)
    actual = matcher(pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups)

    assert len(expected) == len(actual)
    assert all(torch.equal(src_a, src_b) and torch.equal(dst_a, dst_b) for (src_a, dst_a), (src_b, dst_b) in zip(expected, actual))


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="需要可用的昇腾 NPU")
@pytest.mark.parametrize(("use_fl", "dtype"), [(True, torch.float16), (False, torch.bfloat16)])
def test_npu_hungarian_pinned_copy_preserves_indices(monkeypatch, use_fl, dtype):
    """在非默认流上检查立即读回、并列代价、空图和 GT 多于 query 时的匹配索引。"""
    gen = torch.Generator().manual_seed(42)
    matcher = HungarianMatcher(use_fl=use_fl)
    groups = [0, 3, 11]
    with torch.npu.stream(torch.npu.Stream()):
        boxes = torch.rand(3, 8, 4, generator=gen).to("npu", dtype)
        scores = torch.randn(3, 8, 5, generator=gen).to("npu", dtype)
        targets = torch.rand(sum(groups), 4, generator=gen).to("npu")
        classes = torch.randint(5, (sum(groups),), generator=gen).to("npu")
        boxes[:, 1] = boxes[:, 0]
        scores[:, 1] = scores[:, 0]
        host_scores = matcher._cost_to_cpu(scores)
        assert host_scores.is_pinned()
        assert torch.equal(host_scores, scores.cpu())
        with monkeypatch.context() as old:
            old.setattr(HungarianMatcher, "_launch_match", lambda *args: None)
            old.setattr(HungarianMatcher, "_cost_to_cpu", staticmethod(torch.Tensor.cpu))
            expected = matcher(boxes, scores, targets, classes, groups)
        actual = matcher(boxes, scores, targets, classes, groups)

    assert len(actual) == len(expected) == len(groups)
    for (src, dst), (expected_src, expected_dst) in zip(actual, expected):
        assert torch.equal(src, expected_src)
        assert torch.equal(dst, expected_dst)


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="需要可用的昇腾 NPU")
@pytest.mark.parametrize(("queries", "counts"), [(0, [1, 0]), (5, [0, 5, 9]), (11, [7, 0, 1]), (4, [0, 0])])
def test_packed_npu_assignment_matches_independent_layers(monkeypatch, queries, counts):
    """多层共享 GT，两个索引、图像编号和相等代价顺序与逐层参考路径一致。"""
    from ultralytics.models.utils import npu_matching

    layers, classes, batch = 3, 7, len(counts)
    gen = torch.Generator().manual_seed(89)
    device = torch.device("npu", torch.npu.current_device())
    if npu_matching._cost_kernel(device) is None:
        pytest.skip("当前设备没有经验证的紧凑代价核")
    with torch.npu.stream(torch.npu.Stream()):
        boxes = torch.rand(layers, batch, queries, 8, generator=gen).to(device, torch.float16)[..., ::2]
        scores = torch.randn(layers, batch, queries, classes, generator=gen).to(device, torch.bfloat16)
        targets = torch.rand(sum(counts), 4, generator=gen).to(device)
        labels = torch.randint(classes, (sum(counts),), generator=gen).to(device)
        if queries > 1:
            boxes[:, :, 1] = boxes[:, :, 0]
            scores[:, :, 1] = scores[:, :, 0]
        matcher = HungarianMatcher()
        with monkeypatch.context() as base:
            base.setattr(HungarianMatcher, "_launch_match", lambda *args: None)
            expected = [matcher(x, y, targets, labels, counts) for x, y in zip(boxes, scores)]
        pending = matcher._launch_match(boxes, scores, targets, labels, counts)
        packed = pending.solve(packed=True)
        splits = [min(count, queries) for count in counts]
        assert packed.shape == (layers, 3, sum(splits))
        if packed.numel():
            assert packed.is_pinned()
        for row, matches in zip(packed, expected):
            for image, (part, (query, target)) in enumerate(zip(row.split(splits, dim=1), matches)):
                assert part[0].eq(image).all()
                assert torch.equal(part[1], query) and torch.equal(part[2], target)


@pytest.mark.parametrize("backend", ["scipy", "numpy"])
def test_packed_assignment_without_native_extension(monkeypatch, backend):
    """缺少 MMCV 扩展或 SciPy 时，保留原求解器对并列最优解的选择。"""
    import sys

    from ultralytics.models.utils import npu_matching
    from ultralytics.utils import ops

    monkeypatch.setitem(sys.modules, "mmcv", None)
    monkeypatch.setattr(npu_matching, "_native_solver", npu_matching._native_solver.__wrapped__)
    monkeypatch.setattr(ops, "_assignment_solver", None)
    reference = linear_sum_assignment
    if backend == "numpy":
        monkeypatch.setitem(sys.modules, "scipy.optimize", None)
        reference = ops._linear_sum_assignment_numpy
    groups, queries, layers = (0, 5, 17), 11, 3
    costs = torch.randint(-1, 2, (layers, sum(groups), queries), generator=torch.Generator().manual_seed(18)).float()
    pending = npu_matching.PendingAssignment(costs, None, groups)
    indices = pending.solve(packed=False)
    assert ops._assignment_solver is reference
    for layer, matches in enumerate(indices):
        offset = 0
        for count, (query, target) in zip(groups, matches, strict=True):
            expected_query, expected_target = reference(costs[layer, offset : offset + count].T.numpy().astype(np.float64))
            np.testing.assert_array_equal(query.numpy(), expected_query)
            np.testing.assert_array_equal(target.numpy(), expected_target + offset)
            offset += count


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="需要可用的昇腾 NPU")
@pytest.mark.parametrize(
    ("box_type", "score_type", "target_type", "gamma"),
    [(torch.float32, torch.bfloat16, torch.float16, 0.5), (torch.float16, torch.float32, torch.bfloat16, 1.5),
     (torch.bfloat16, torch.float16, torch.float32, 3.0)],
)
def test_packed_cost_preserves_independent_precision(monkeypatch, box_type, score_type, target_type, gamma):
    """独立精度、反向框与非平方 Focal 指数均与参考路径逐位一致。"""
    from ultralytics.models.utils import npu_matching

    device = torch.device("npu", torch.npu.current_device())
    if npu_matching._cost_kernel(device) is None:
        pytest.skip("当前设备没有经验证的紧凑代价核")
    groups = [0, 5, 13]
    gen = torch.Generator().manual_seed(92)
    boxes = torch.rand(2, 3, 9, 4, generator=gen).to(device, box_type)
    scores = torch.randn(2, 3, 9, 5, generator=gen).to(device, score_type)
    targets = torch.rand(sum(groups), 4, generator=gen).to(device, target_type)
    labels = torch.randint(5, (sum(groups),), generator=gen).to(device)
    boxes[0, 1, 0] = boxes.new_tensor([0.5, 0.5, -0.2, -0.2])
    targets[0] = targets.new_tensor([0.5, 0.5, 0.03, 0.03])
    old_cost = []
    matcher = HungarianMatcher(gamma=gamma, alpha=0.33)

    def copy_cost(value):
        host = value.cpu()
        old_cost.append(host)
        return host

    with monkeypatch.context() as reference:
        reference.setattr(HungarianMatcher, "_launch_match", lambda *args: None)
        reference.setattr(matcher, "_cost_to_cpu", copy_cost)
        expected = [matcher(x, s, targets, labels, groups) for x, s in zip(boxes, scores, strict=True)]
    pending = matcher._launch_match(boxes, scores, targets, labels, groups)
    actual = pending.solve(packed=False)
    valid_cost = torch.stack([torch.cat([plane[i, :, :n].T for i, n in enumerate(groups)]) for plane in old_cost])
    assert torch.equal(pending.costs, valid_cost)
    for actual_layer, expected_layer in zip(actual, expected, strict=True):
        for actual_pair, expected_pair in zip(actual_layer, expected_layer, strict=True):
            assert all(torch.equal(x, y) for x, y in zip(actual_pair, expected_pair, strict=True))


@pytest.mark.parametrize("with_backward", [False, True])
def test_checked_assignment_precedes_parameter_gradient(with_backward):
    """求解错误在模型参数得到梯度前报告，只前向时在显式训练作用域退出前报告。"""
    from ultralytics.models.utils.npu_matching import checked_predictions, checked_training_step

    class InvalidAssignment:
        def check(self):
            raise RuntimeError("求解失败")

    leaf = torch.tensor(2.0, requires_grad=True)
    fixed = torch.tensor(7.0)
    assert checked_predictions(InvalidAssignment(), leaf, fixed) is None
    with pytest.raises(RuntimeError, match="求解失败"), checked_training_step():
        trainable, frozen = checked_predictions(InvalidAssignment(), leaf * 3, fixed)
        assert trainable.requires_grad and not frozen.requires_grad
        if with_backward:
            (trainable + frozen).backward()
    assert leaf.grad is None
