"""验证本地 RT-DETR 优化与上游动态输入、去噪目标截断兼容。"""

import pytest
import torch

from ultralytics.models.utils.loss import RTDETRDetectionLoss
from ultralytics.models.utils.ops import get_cdn_group
from ultralytics.nn.modules.head import RTDETRDecoder
from ultralytics.nn.modules.transformer import AIFI


@pytest.mark.parametrize("learnt_query", (False, True))
@torch.no_grad()
def test_gather_query_selection_preserves_dynamic_small_inputs(learnt_query):
    """查询不足时限制 top-k，导出后仍可切换输入大小及 batch。"""
    head = RTDETRDecoder(
        nc=2, ch=(16,), hd=32, nq=8, nh=4, ndl=1, d_ffn=64, learnt_init_query=learnt_query
    ).eval()
    head.export, head.dynamic, head.format = True, True, "torchscript"
    traced = torch.jit.trace(head, ([torch.randn(1, 16, 2, 2)],), check_trace=False)
    for batch, h, w in ((1, 1, 1), (2, 2, 2), (1, 3, 4)):
        inputs = [torch.randn(batch, 16, h, w)]
        expected = head(inputs)
        actual = traced(inputs)
        assert actual.shape == (batch, min(8, h * w * 2), 6)
        torch.testing.assert_close(actual, expected)


@torch.no_grad()
def test_cached_aifi_preserves_dynamic_trace():
    """位置编码缓存不固定导出图的空间尺寸。"""
    aifi = AIFI(16, cm=32, num_heads=4).eval()
    aifi(torch.randn(1, 16, 2, 2))
    traced = torch.jit.trace(aifi, torch.randn(1, 16, 2, 2), check_trace=False)
    inputs = torch.randn(2, 16, 3, 4)
    torch.testing.assert_close(traced(inputs), aifi(inputs))


@pytest.mark.parametrize("batched", (False, True))
def test_denoising_cap_keeps_original_target_mapping(batched):
    """批量索引与 NPU scatter 路径保留上游截断目标映射及 loss 梯度。"""
    groups = [5, 0, 7]
    batch = {
        "cls": torch.arange(12) % 2,
        "bboxes": torch.rand(12, 4),
        "batch_idx": torch.tensor([0] * 5 + [2] * 7),
        "gt_groups": groups,
    }
    _, boxes, _, meta = get_cdn_group(
        batch, 2, 8, torch.randn(2, 16), num_dn=3, cls_noise_ratio=0, box_noise_scale=0, training=True
    )
    assert meta["dn_num_split"] == [6, 8]
    offsets = (0, 5, 5)
    for image, (original, positive) in enumerate(zip(meta["dn_gt_idx"], meta["dn_pos_idx"])):
        assert original.numel() == min(groups[image], 3)
        assert ((original >= offsets[image]) & (original < offsets[image] + groups[image])).all()
        torch.testing.assert_close(boxes[image, positive], batch["bboxes"][original])
    loss_fn = RTDETRDetectionLoss(nc=2)
    loss_fn._use_legacy_loss = not batched
    pred_boxes = torch.rand(2, 3, 8, 4, requires_grad=True)
    pred_scores = torch.randn(2, 3, 8, 2, requires_grad=True)
    dn_boxes = torch.rand(2, 3, 6, 4, requires_grad=True)
    dn_scores = torch.randn(2, 3, 6, 2, requires_grad=True)
    losses = loss_fn((pred_boxes, pred_scores), batch, dn_bboxes=dn_boxes, dn_scores=dn_scores, dn_meta=meta)
    sum(losses.values()).backward()
    for tensor in (pred_boxes, pred_scores, dn_boxes, dn_scores):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="需要昇腾设备")
@pytest.mark.parametrize("queries", [7, 50])
def test_decoder_selected_rows_match_gather(queries):
    torch.manual_seed(78)
    device = torch.device("npu", torch.npu.current_device())
    head = RTDETRDecoder(nc=5, ch=(32, 32), hd=32, nq=queries, nh=4, ndl=1).to(device)
    feats = torch.randn(2, 32, 29, device=device).transpose(1, 2).requires_grad_()

    def run(export):
        head.export = export
        outputs = head._get_decoder_input(feats, [[5, 5], [2, 2]])
        loss = outputs[2].sum() + outputs[3].sum()
        return (*outputs, *torch.autograd.grad(loss, (feats, head.enc_score_head.weight)))

    for actual, expected in zip(run(False), run(True)):
        torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="需要昇腾设备")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_decoder_proposal_projection_gradients(dtype):
    torch.manual_seed(32)
    device = torch.device("npu", torch.npu.current_device())
    head = RTDETRDecoder(nc=16, ch=(64, 64), hd=64, nq=17, nh=4, ndl=1).to(device)
    feats = torch.randn(2, 64, 85, device=device, dtype=dtype).transpose(1, 2).requires_grad_()
    # 包含无效锚点，同时覆盖成批、不连续的特征输入。
    shapes = [[9, 9], [2, 2]]
    head.anchors, head.valid_mask = head._generate_anchors(shapes, feats)
    head.valid_mask[:, ::5] = False
    head.shapes = shapes
    variables = (feats, *head.enc_output.parameters(), *head.enc_score_head.parameters(), *head.enc_bbox_head.parameters())

    def run():
        outputs = head._get_decoder_input(feats, shapes)
        loss = outputs[2].float().square().sum() + outputs[3].float().square().sum()
        return outputs, torch.autograd.grad(loss, variables)

    with torch.autocast("npu", dtype=dtype):
        assert head._can_recompute_proposals(feats)
        actual, grads = run()
        calls = []
        with head.enc_output[0].register_forward_hook(lambda m, x, y: calls.append(x[0].shape)):
            assert not head._can_recompute_proposals(feats)
            expected, reference = run()
        assert calls == [feats.shape]
        with torch.no_grad():
            assert not head._can_recompute_proposals(feats)
    for x, y in zip(actual, expected):
        torch.testing.assert_close(x.cpu(), y.cpu(), rtol=0, atol=0)
    for x, y in zip(grads, reference):
        relative = (x.float() - y.float()).norm() / y.float().norm().clamp_min(1e-10)
        assert relative.item() < 0.001
