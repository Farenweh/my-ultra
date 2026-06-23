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


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="需要昇腾设备")
def test_npu_sparse_assignment_matches_dense_metrics():
    """检查两种分支共用的候选索引，包括完全无候选的图和半精度分类分数。"""
    from ultralytics.utils.tal import TaskAlignedAssigner

    assigner = TaskAlignedAssigner(num_classes=3, alpha=0.5, beta=6.0)
    assigner.bs, assigner.n_max_boxes = 2, 2
    boxes = torch.tensor([[[0, 0, 4, 4], [2, 2, 5, 5]], [[0, 0, 0, 0], [0, 0, 0, 0]]], dtype=torch.float32).npu()
    predictions = boxes[0, [0, 1, 0]].repeat(2, 1, 1)
    labels = torch.tensor([[[1], [2]], [[0], [0]]]).npu()
    scores = torch.linspace(0.05, 0.95, 18).reshape(2, 3, 3).half().npu()
    valid = torch.tensor([[[1, 0, 1], [1, 1, 0]], [[0, 0, 0], [0, 0, 0]]], dtype=torch.bool).npu()
    for mask in (valid, torch.zeros_like(valid)):
        indices = mask.nonzero(as_tuple=True)
        dense_scores = scores.transpose(1, 2).gather(1, labels.expand(-1, -1, 3)).masked_fill(~mask, 0)
        dense_iou = boxes.new_zeros(mask.shape)
        b, g, a = indices
        dense_iou[indices] = assigner.iou_calculation(boxes[b, g], predictions[b, a])
        squared = dense_iou * dense_iou
        expected = dense_scores.sqrt() * (squared * squared) * squared
        metric, overlap = assigner.get_box_metrics(scores, predictions, labels, boxes, mask)
        torch.testing.assert_close(metric, expected, rtol=0, atol=0)
        torch.testing.assert_close(overlap, dense_iou, rtol=0, atol=0)
