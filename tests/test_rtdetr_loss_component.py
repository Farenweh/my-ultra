from __future__ import annotations

import pytest
import torch

from ultralytics.models.utils.loss import RTDETRDetectionLoss
from ultralytics.models.utils.ops import HungarianMatcher, get_cdn_group


def test_get_cdn_group_preserves_output_dtypes():
    torch.manual_seed(0)
    batch = {
        "cls": torch.randint(0, 10, (5,), dtype=torch.long),
        "bboxes": torch.rand(5, 4, dtype=torch.float16),
        "batch_idx": torch.tensor([0, 0, 1, 1, 1], dtype=torch.long),
        "gt_groups": [2, 3],
    }
    class_embed = torch.randn(10, 16, dtype=torch.float32)

    padding_cls, padding_bbox, attn_mask, dn_meta = get_cdn_group(
        batch=batch,
        num_classes=10,
        num_queries=32,
        class_embed=class_embed,
        num_dn=20,
        training=True,
    )

    assert padding_cls is not None and padding_bbox is not None and attn_mask is not None and dn_meta is not None
    assert padding_cls.dtype == class_embed.dtype
    assert padding_bbox.dtype == batch["bboxes"].dtype
    assert attn_mask.dtype == torch.bool
    width = 2 * max(batch["gt_groups"])
    num_dn = dn_meta["dn_num_split"][0]
    expected_mask = torch.tensor(
        [[j < num_dn and i // width != j // width for j in range(len(attn_mask))] for i in range(len(attn_mask))]
    )
    assert torch.equal(attn_mask, expected_mask)


def test_get_cdn_group_builds_cpu_positive_indices_for_uneven_groups():
    """Denoising正样本索引应在CPU上构造，并保持不均匀/空图分组语义。"""
    torch.manual_seed(1)
    gt_groups = [2, 0, 3]
    batch = {
        "cls": torch.randint(0, 10, (sum(gt_groups),), dtype=torch.long),
        "bboxes": torch.rand(sum(gt_groups), 4),
        "batch_idx": torch.tensor([0, 0, 2, 2, 2], dtype=torch.long),
        "gt_groups": gt_groups,
    }
    _, _, _, dn_meta = get_cdn_group(
        batch=batch,
        num_classes=10,
        num_queries=32,
        class_embed=torch.randn(10, 16),
        num_dn=20,
        training=True,
    )

    assert dn_meta is not None
    max_gt, num_group = max(gt_groups), dn_meta["dn_num_group"]
    group_offsets = max_gt * 2 * torch.arange(num_group).unsqueeze(1)
    expected = [(torch.arange(num_gt).unsqueeze(0) + group_offsets).reshape(-1) for num_gt in gt_groups]
    assert all(actual.device.type == "cpu" for actual in dn_meta["dn_pos_idx"])
    assert all(torch.equal(actual, target) for actual, target in zip(dn_meta["dn_pos_idx"], expected))


def test_rtdetr_loss_component_forward():
    torch.manual_seed(0)
    bs = 2
    nc = 30
    hidden_dim = 64
    num_queries = 64
    num_dn = 40
    decoder_layers = 3
    gt_groups = [3, 2]
    total_gt = sum(gt_groups)

    batch = {
        "cls": torch.randint(0, nc, (total_gt,), dtype=torch.long),
        "bboxes": torch.rand(total_gt, 4),
        "batch_idx": torch.tensor([0, 0, 0, 1, 1], dtype=torch.long),
        "gt_groups": gt_groups,
    }
    class_embed = torch.randn(nc, hidden_dim)
    _, _, _, dn_meta = get_cdn_group(
        batch=batch,
        num_classes=nc,
        num_queries=num_queries,
        class_embed=class_embed,
        num_dn=num_dn,
        training=True,
    )
    assert dn_meta is not None
    dn_q = dn_meta["dn_num_split"][0]

    main_layers = decoder_layers + 1  # encoder + decoder outputs
    pred_bboxes = torch.rand(main_layers, bs, num_queries, 4)
    pred_scores = torch.randn(main_layers, bs, num_queries, nc)
    dn_bboxes = torch.rand(decoder_layers, bs, dn_q, 4)
    dn_scores = torch.randn(decoder_layers, bs, dn_q, nc)

    criterion = RTDETRDetectionLoss(nc=nc, use_vfl=True)
    losses = criterion(
        preds=(pred_bboxes, pred_scores),
        batch=batch,
        dn_bboxes=dn_bboxes,
        dn_scores=dn_scores,
        dn_meta=dn_meta,
    )

    assert "loss_class" in losses and "loss_bbox" in losses and "loss_giou" in losses
    assert "loss_class_dn" in losses and "loss_bbox_dn" in losses and "loss_giou_dn" in losses
    assert all(torch.isfinite(v).item() for v in losses.values())


def test_hungarian_padding_mixed_empty_groups_matches_per_image():
    """向量化 padding 在 batch 含空图时应与逐图匹配一致。"""
    torch.manual_seed(7)
    matcher = HungarianMatcher(cost_gain={"class": 2, "bbox": 5, "giou": 2})
    gt_groups = [2, 0, 1]
    pred_bboxes = torch.rand(3, 32, 4)
    pred_scores = torch.randn(3, 32, 6)
    gt_bboxes = torch.rand(sum(gt_groups), 4)
    gt_cls = torch.randint(0, 6, (sum(gt_groups),), dtype=torch.long)

    batched = matcher(pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups)
    expected = []
    offset = 0
    for index, num_gt in enumerate(gt_groups):
        expected_src, expected_dst = matcher(
            pred_bboxes[index : index + 1],
            pred_scores[index : index + 1],
            gt_bboxes[offset : offset + num_gt],
            gt_cls[offset : offset + num_gt],
            [num_gt],
        )[0]
        expected.append((expected_src, expected_dst + offset))
        offset += num_gt

    for (batched_src, batched_dst), (expected_src, expected_dst) in zip(batched, expected):
        assert torch.equal(batched_src, expected_src)
        assert torch.equal(batched_dst, expected_dst)


def test_denoising_embedding_gradient_storage_and_noise_free_boxes():
    """截断后每个正、负位置均对应原框，嵌入梯度可直接交给融合优化器。"""
    groups = [2, 0, 6]
    classes, width = 7, 13
    batch = {
        "bboxes": torch.rand(sum(groups), 4),
        "cls": torch.tensor([2, 1, 0, 0, 3, 2, 4, 6]),
        "gt_groups": groups,
        "batch_idx": torch.arange(len(groups)).repeat_interleave(torch.tensor(groups)),
    }
    weight = torch.randn(classes, width, requires_grad=True)
    embeddings, boxes, _, meta = get_cdn_group(
        batch, classes, 19, weight, num_dn=4, cls_noise_ratio=0, box_noise_scale=0, training=True
    )
    upstream = torch.randn_like(embeddings)
    expected_gradient = torch.zeros_like(weight)
    for image, (gt, positive) in enumerate(zip(meta["dn_gt_idx"], meta["dn_pos_idx"])):
        positions = torch.cat((positive, positive + 4))
        original = gt.repeat(2)
        torch.testing.assert_close(boxes[image, positions], batch["bboxes"][original])
        expected_gradient.index_add_(0, batch["cls"][original], upstream[image, positions])
    gradient = torch.autograd.grad(embeddings, weight, upstream)[0]
    torch.testing.assert_close(gradient, expected_gradient)
    assert gradient.storage_offset() == 0
    assert gradient.untyped_storage().nbytes() == gradient.numel() * gradient.element_size()


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="需要可用的昇腾 NPU")
@pytest.mark.parametrize("budget", [3, 17])
def test_packed_denoising_training_indices_and_mask(budget):
    """稠密截断与多组查询都保留原 GT 序号，重复调用的掩码可独立原地修改。"""
    device = torch.device("npu", torch.npu.current_device())
    groups, classes, queries = [2, 0, 7], 5, 13
    gen = torch.Generator().manual_seed(691)
    batch = dict(
        gt_groups=groups, cls=torch.randint(classes, (sum(groups),), generator=gen).to(device),
        bboxes=torch.rand(sum(groups), 4, generator=gen).to(device),
        batch_idx=torch.repeat_interleave(torch.arange(len(groups)), torch.tensor(groups)).to(device),
    )
    embedding = torch.randn(classes, 7, generator=gen).to(device)
    torch.manual_seed(912)
    ordinary = get_cdn_group(batch, classes, queries, embedding, num_dn=budget, training=True)
    torch.manual_seed(912)
    stream = torch.npu.Stream(device=device)
    stream.wait_stream(torch.npu.current_stream(device))
    with torch.npu.stream(stream):
        packed = get_cdn_group(dict(batch, _packed_dn_indices=True), classes, queries, embedding, num_dn=budget, training=True)
        checked = [v.cpu() for v in packed[:3]]
        packed[2].logical_not_()
        indices = packed[3]["dn_match_indices"].cpu()
    for actual, expected in zip(checked, ordinary[:3], strict=True):
        assert torch.equal(actual, expected.cpu())
    meta = ordinary[3]
    matches = RTDETRDetectionLoss.get_dn_match_indices(meta["dn_pos_idx"], meta["dn_num_group"], meta["dn_gt_idx"])
    (image, query), target = RTDETRDetectionLoss._get_index(matches)
    assert torch.equal(indices, torch.stack((image, query, target)))
    assert torch.equal(ordinary[2].cpu(), checked[2])


@pytest.mark.parametrize("use_fl,use_vfl", [(False, False), (True, False), (True, True)])
def test_empty_targets_keep_classification_gradient_and_independent_dn_zeros(use_fl, use_vfl):
    """全负图仍对分类预测求梯度，对一个去噪占位损失的修改不影响其他项。"""
    from ultralytics.models.utils.loss import RTDETRDetectionLoss

    classes, queries = 5, 11
    scores = torch.randn(3, 2, queries, classes, generator=torch.Generator().manual_seed(108)).requires_grad_()
    boxes = torch.zeros(3, 2, queries, 4)
    batch = {"cls": torch.empty(0, dtype=torch.long), "bboxes": torch.empty(0, 4), "gt_groups": [0, 0]}
    criterion = RTDETRDetectionLoss(nc=classes, use_fl=use_fl, use_vfl=use_vfl)
    actual = criterion((boxes, scores), batch)

    labels = torch.zeros_like(scores)
    per_class = torch.nn.functional.binary_cross_entropy_with_logits(scores, labels, reduction="none")
    if use_fl:
        negative_weight = (1 - (1 - scores.sigmoid())).pow(criterion.fl.gamma) * (1 - criterion.fl.alpha)
        expected = (per_class * negative_weight).mean(2).sum((1, 2)) / (1 / queries)
    else:
        expected = per_class.mean(2).sum((1, 2))
    torch.testing.assert_close(actual["loss_class"], expected[-1])
    torch.testing.assert_close(actual["loss_class_aux"], expected[:-1].sum())
    computed_grad = torch.autograd.grad(actual["loss_class"] + actual["loss_class_aux"], scores)[0]
    torch.testing.assert_close(computed_grad, torch.autograd.grad(expected.sum(), scores)[0])
    placeholders = [value for key, value in actual.items() if key.endswith("_dn")]
    assert all(value.ndim == 0 and value.item() == 0 for value in placeholders)
    placeholders[0].fill_(1)
    assert all(value.item() == 0 for value in placeholders[1:])


def test_npu_without_capture_query_uses_synchronous_paths(monkeypatch):
    """缺少流捕获查询时沿用普通掩码和同步求解。"""
    from types import SimpleNamespace

    from ultralytics.models.utils import npu_matching, ops

    device = SimpleNamespace(type="npu")
    monkeypatch.setattr(torch, "npu", SimpleNamespace(), raising=False)
    sentinel = object()
    monkeypatch.setattr(ops, "_make_denoising_mask", lambda *args: sentinel)
    assert ops._denoising_mask(7, 1, 1, device) is sentinel
    monkeypatch.setattr(npu_matching, "_native_solver", lambda: object())
    pending = npu_matching.PendingAssignment(torch.empty(1, 1, 1), object(), (1,))
    assert pending.queue_indices(device) is None
