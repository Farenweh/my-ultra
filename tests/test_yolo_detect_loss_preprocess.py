from __future__ import annotations

import pytest
import torch

from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.ops import xywh2xyxy


def test_v8_detection_loss_preprocess_handles_sparse_batch_indices():
    loss = object.__new__(v8DetectionLoss)
    loss.device = torch.device("cpu")
    scale = torch.tensor([100.0, 100.0, 100.0, 100.0])
    targets = torch.tensor(
        [
            [0.0, 1.0, 0.50, 0.50, 0.20, 0.20],
            [2.0, 3.0, 0.25, 0.25, 0.10, 0.10],
            [2.0, 4.0, 0.75, 0.75, 0.20, 0.20],
        ]
    )

    out = loss.preprocess(targets, batch_size=4, scale_tensor=scale)
    from_host_counts = loss.preprocess(targets, batch_size=4, scale_tensor=scale, gt_groups=[1, 0, 2, 0])

    assert out.shape == (4, 2, 5)
    torch.testing.assert_close(from_host_counts, out, rtol=0, atol=0)
    assert torch.equal(out[1], torch.zeros_like(out[1]))
    assert torch.equal(out[3], torch.zeros_like(out[3]))
    assert out[0, 0, 0] == 1
    assert torch.allclose(out[0, 0, 1:5], xywh2xyxy(targets[0, 2:6] * scale))
    assert torch.equal(out[0, 1], torch.zeros_like(out[0, 1]))
    assert torch.equal(out[2, :, 0], torch.tensor([3.0, 4.0]))
    assert torch.allclose(out[2, 1, 1:5], xywh2xyxy(targets[2, 2:6] * scale))


def test_v8_detection_loss_preprocess_empty_targets():
    loss = object.__new__(v8DetectionLoss)
    loss.device = torch.device("cpu")

    out = loss.preprocess(torch.zeros(0, 6), batch_size=3, scale_tensor=torch.ones(4))

    assert out.shape == (3, 0, 5)


def test_positive_l1_preserves_rectangular_normalization_and_gradients():
    """在矩形图上对照先归一化再取正样本的 L1，覆盖背景梯度和空批次。"""
    from ultralytics.utils.loss import BboxLoss
    from ultralytics.utils.tal import bbox2dist

    criterion = BboxLoss(reg_max=1)
    stride = torch.tensor([[8.0], [16.0], [32.0]])
    anchors = torch.tensor([[1.0, 2.0], [3.0, 4.0], [2.0, 2.0]])
    boxes = torch.tensor([0.0, 0.0, 5.0, 6.0]).expand(2, 3, 4)
    scores = torch.ones(2, 3, 1)
    pred = torch.ones(2, 3, 4, requires_grad=True)
    imgsz = torch.tensor([320.0, 640.0])
    for mask in (torch.tensor([[True, False, True], [False, True, False]]), torch.zeros(2, 3, dtype=torch.bool)):
        _, actual = criterion(pred, boxes, anchors, boxes, scores, scores.sum(), mask, imgsz, stride)
        scale = imgsz[[1, 0, 1, 0]]
        target = bbox2dist(anchors, boxes) * stride / scale
        expected = ((pred * stride / scale - target).abs().mean(-1)[mask]).sum() / scores.sum()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, pred)[0], torch.autograd.grad(expected, pred)[0])


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="需要昇腾设备")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_npu_sparse_assignment_matches_dense_metrics(dtype):
    """检查两种分支共用的候选索引，包括完全无候选的图和半精度分类分数。"""
    from ultralytics.utils.tal import TaskAlignedAssigner

    assigner = TaskAlignedAssigner(num_classes=3, alpha=0.5, beta=6.0)
    assigner.bs, assigner.n_max_boxes = 2, 2
    boxes = torch.tensor([[[0, 0, 4, 4], [2, 2, 5, 5]], [[0, 0, 0, 0], [0, 0, 0, 0]]], dtype=torch.float32).npu()
    predictions = boxes[0, [0, 1, 0]].repeat(2, 1, 1)
    labels = torch.tensor([[[1], [2]], [[0], [0]]]).npu()
    scores = torch.linspace(0.05, 0.95, 18).reshape(2, 3, 3).to(dtype).npu()
    valid = torch.tensor([[[1, 0, 1], [1, 1, 0]], [[0, 0, 0], [0, 0, 0]]], dtype=torch.bool).npu()
    for mask in (valid, torch.zeros_like(valid)):
        indices = mask.nonzero(as_tuple=True)
        dense_scores = scores.transpose(1, 2).gather(1, labels.expand(-1, -1, 3)).masked_fill(~mask, 0)
        dense_iou = boxes.new_zeros(mask.shape)
        b, g, a = indices
        dense_iou[indices] = assigner.iou_calculation(boxes[b, g], predictions[b, a])
        squared = dense_iou * dense_iou
        expected = dense_scores.sqrt() * (squared * squared) * squared
        for kwargs in ({}, {"candidate_indices": indices}):
            metric, overlap = assigner.get_box_metrics(scores, predictions, labels, boxes, mask, **kwargs)
            torch.testing.assert_close(metric, expected, rtol=0, atol=0)
            torch.testing.assert_close(overlap, dense_iou, rtol=0, atol=0)


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="需要昇腾设备")
@pytest.mark.parametrize(("num_boxes", "topk2"), [(1, 3), (7, 1), (47, 3)])
def test_npu_assignment_conflicts_match_cpu(num_boxes, topk2):
    """比较无目标、并列最高和多目标争夺同一锚点时的分配及返回类型。"""
    from ultralytics.utils.tal import TaskAlignedAssigner

    generator = torch.Generator().manual_seed(728)
    mask = torch.randint(0, 2, (2, 17, num_boxes), dtype=torch.int8, generator=generator).transpose(1, 2)
    mask[:, :, 0] = 0
    mask[:, :, 1] = 1
    overlaps = torch.rand(mask.shape, generator=generator)
    overlaps[:, :, 1] = 1
    metrics = torch.rand(mask.shape, generator=generator)
    assigner = TaskAlignedAssigner(topk=3, topk2=topk2)
    indices, foreground, assigned = assigner.select_highest_overlaps(mask, overlaps, num_boxes, metrics)
    actual = assigner.select_highest_overlaps(mask.npu(), overlaps.npu(), num_boxes, metrics.npu())
    for got, expected in zip(actual, (indices, foreground.long(), assigned)):
        torch.testing.assert_close(got.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="需要昇腾设备")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_npu_nonzero_indices_preserve_gathers_and_gradients(dtype):
    """按非空、单点和空掩码检查两维及三维坐标的顺序、下游损失与反向。"""
    from ultralytics.utils.npu import nonzero_indices

    for shape in ((3, 17), (2, 5, 17)):
        pattern = torch.arange(torch.Size(shape).numel()).reshape(shape).transpose(-2, -1)
        for mask in ((pattern % 3 == 0), pattern == 1, pattern < 0):
            mask = mask.npu()
            indices = nonzero_indices(mask)
            reference = mask.nonzero(as_tuple=True)
            for got, want in zip(indices, reference):
                assert got.is_contiguous() and got.dtype == torch.long
                torch.testing.assert_close(got, want, rtol=0, atol=0)
            values = torch.arange(mask.numel() * 2, dtype=torch.float32).reshape(*mask.shape, 2).to("npu", dtype)
            values.requires_grad_()
            expected = values[reference].float().square().sum()
            actual = values[indices].float().square().sum()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(
                torch.autograd.grad(actual, values)[0], torch.autograd.grad(expected, values)[0], rtol=0, atol=0
            )
