"""覆盖 RoI 采样的边界语义与实际 NPU 训练梯度。"""

from copy import deepcopy

import pytest
import torch
import torch.nn.functional as F
from torchvision.ops import roi_align

from ultralytics.utils.checks import IS_ASCEND
from ultralytics.utils.roi import roi_align_batched, roi_crop


@pytest.mark.parametrize("device", ["cpu", pytest.param("npu", marks=pytest.mark.skipif(not IS_ASCEND, reason="需要 NPU"))])
@pytest.mark.parametrize("extrapolation_value", [0.0, 2.0])
def test_roi_crop_outputs_and_gradients(device, extrapolation_value):
    torch.manual_seed(23)
    features = torch.randn(2, 4, 5, 9).to(device).requires_grad_()
    boxes = torch.tensor(
        [[[0.1, 0.2, 0.8, 0.7], [-0.5, 0.1, 0.4, 0.6]], [[0.91, 0.8, 0.11, 0.1], [0.1, 0.1, 0.6, 1.3]]],
        device=device,
        requires_grad=True,
    )
    result = roi_crop(features, boxes, (1, 3), extrapolation_value=extrapolation_value)
    start = boxes[..., :2]
    end = boxes[..., 2:]
    x = start[..., 0, None] + (end[..., 0] - start[..., 0])[..., None] * boxes.new_tensor([0.0, 0.5, 1.0])
    y = ((start[..., 1] + end[..., 1]) / 2)[..., None].expand_as(x)
    grid = torch.stack((x, y), -1).reshape(4, 1, 3, 2)
    repeated = features.repeat_interleave(2, dim=0)
    reference = F.grid_sample(repeated, grid * 2 - 1, align_corners=True)
    valid = ((grid >= 0) & (grid <= 1)).all(dim=-1)[:, None]
    reference = torch.where(valid, reference, extrapolation_value).reshape_as(result)
    torch.testing.assert_close(result, reference)
    grad_output = torch.randn_like(result)
    for actual, expected in zip(
        torch.autograd.grad(result, (features, boxes), grad_output),
        torch.autograd.grad(reference, (features, boxes), grad_output),
    ):
        torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)


def test_roi_crop_empty_backward():
    features = torch.ones(2, 4, 5, 9).requires_grad_()
    boxes = torch.empty(2, 0, 4, requires_grad=True)
    result = roi_crop(features, boxes, (4, 6))
    assert result.shape == (2, 0, 4, 4, 6)
    dx, db = torch.autograd.grad(result.sum(), (features, boxes))
    assert not dx.any()
    assert db.shape == boxes.shape


def test_roi_crop_single_pixel_axis():
    features = torch.tensor([[[[1.0, 3.0, 5.0]]]], requires_grad=True)
    boxes = torch.tensor([[[0.0, 2.0, 1.0, 3.0]]], requires_grad=True)
    with torch.inference_mode():
        roi_crop(features, boxes, (2, 3))
    result = roi_crop(features, boxes, (2, 3))
    torch.testing.assert_close(result, features[:, None].expand(1, 1, 1, 2, 3))
    _, grad_boxes = torch.autograd.grad(result.sum(), (features, boxes))
    torch.testing.assert_close(grad_boxes[..., 1::2], torch.zeros_like(grad_boxes[..., 1::2]))


@pytest.mark.skipif(not IS_ASCEND, reason="需要 NPU")
def test_npu_roi_crop_fused_grid_matches_tensor_path(monkeypatch):
    pytest.importorskip("triton")
    from ultralytics.utils import roi as roi_module

    monkeypatch.setattr(torch.npu.matmul, "allow_hf32", False)
    torch.manual_seed(51)
    features = torch.randn(2, 8, 41, 37, device="npu", requires_grad=True)
    starts = torch.rand(2, 96, 2, device="npu") * 0.9 - 0.1
    boxes = torch.cat((starts, starts + torch.rand_like(starts) * 0.4), -1).requires_grad_()
    difference = torch.randn(2, 96, 8, 14, 14, device="npu")
    with monkeypatch.context() as patch:
        patch.setattr(roi_module, "_get_npu_crop_grid", lambda: None)
        baseline = roi_crop(features, boxes, (14, 14))
        expected = torch.autograd.grad(baseline, (features, boxes), difference)

    def reject_tensor_fallback(*args, **kwargs):
        pytest.fail("RoICrop 的受支持配置回退到了 PyTorch 网格。")

    monkeypatch.setattr(roi_module, "_sampling_fraction", reject_tensor_fallback)
    result = roi_crop(features, boxes, (14, 14))
    actual = torch.autograd.grad(result, (features, boxes), difference)
    for got, want in zip((result, *actual), (baseline, *expected)):
        rel_error = (got - want).norm() / want.norm().clamp_min(1e-8)
        assert rel_error.item() < 5e-5


@pytest.mark.skipif(not IS_ASCEND, reason="需要 NPU")
@pytest.mark.parametrize(("sampling_ratio", "aligned"), [(-1, False), (-1, True), (2, True)])
def test_npu_roi_align_batched_matches_torchvision(sampling_ratio, aligned):
    torch.manual_seed(43)
    features = torch.randn(2, 33, 18, 25, requires_grad=True)
    boxes = torch.tensor([[[0.2, 0.2, 0.7, 0.8], [4.2, 3.5, 21.2, 16.3]],
                          [[0.2, 1.3, 19.2, 18.4], [1.0, 1.0, 1.0, 1.0]]])
    output_size = (3, 5)
    expected = roi_align(features, list(boxes.unbind(0)), output_size, 1.0, sampling_ratio, aligned)
    grad_output = torch.randn_like(expected)
    actual_features = features.detach().npu().requires_grad_()
    actual = roi_align_batched(actual_features, boxes.npu(), output_size, 1.0, sampling_ratio, aligned)
    torch.testing.assert_close(actual.cpu(), expected, atol=8e-6, rtol=4e-5)
    actual_grad = torch.autograd.grad(actual, actual_features, grad_output.npu())[0].cpu()
    expected_grad = torch.autograd.grad(expected, features, grad_output)[0]
    torch.testing.assert_close(actual_grad, expected_grad, atol=8e-6, rtol=4e-5)


@pytest.mark.skipif(not IS_ASCEND, reason="需要 NPU")
def test_npu_roi_align_empty_backward():
    features = torch.randn(2, 32, 7, 9, device="npu", requires_grad=True)
    boxes = torch.empty(2, 0, 4, device="npu")
    result = roi_align_batched(features, boxes, (3, 5))
    assert result.shape == (0, 32, 3, 5)
    (gradient,) = torch.autograd.grad(result.sum(), features)
    assert not gradient.any().item()


@pytest.mark.skipif(not IS_ASCEND, reason="需要 NPU")
def test_sam3_geometry_encoder_uses_native_roi_align(monkeypatch):
    from ultralytics.models.sam.sam3.geometry_encoders import SequenceGeometryEncoder

    torch.manual_seed(7)
    encoder = SequenceGeometryEncoder(
        boxes_direct_project=False, boxes_pool=True, boxes_pos_enc=False, d_model=8, pos_enc=None, num_layers=0,
        layer=None, roi_size=3
    ).train()
    features = torch.randn(2, 8, 10, 12, requires_grad=True)
    boxes = torch.tensor([[[0.3, 0.4, 0.25, 0.3], [0.6, 0.5, 0.3, 0.25]]])
    mask = torch.zeros(2, 1, dtype=torch.bool)
    labels = torch.tensor([[1, 0]])
    expected, _ = encoder._encode_boxes(boxes, mask, labels, features)
    expected_grad = torch.autograd.grad(expected.sum(), features)[0]

    def reject_cpu_fallback(*args, **kwargs):
        pytest.fail("SAM3 的 NPU RoIAlign 调用了 Torchvision 回退。")

    monkeypatch.setattr("torchvision.ops.roi_align", reject_cpu_fallback)
    monkeypatch.setattr(torch.npu.conv, "allow_hf32", False)
    npu_encoder = deepcopy(encoder).npu()
    actual_features = features.detach().npu().requires_grad_()
    actual, _ = npu_encoder._encode_boxes(boxes.npu(), mask.npu(), labels.npu(), actual_features)
    actual_grad = torch.autograd.grad(actual.sum(), actual_features)[0]
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(actual_grad.cpu(), expected_grad, atol=1e-5, rtol=1e-4)


@pytest.mark.skipif(not IS_ASCEND, reason="需要 NPU")
@pytest.mark.parametrize("dtype", (torch.float16, torch.float32))
def test_sam3_roi_packing_preserves_pixel_coordinates(dtype):
    """实际提示框来自 R,B,4 布局，半精度转换必须维持逐步舍入。"""
    from ultralytics.utils.ops import xywh2xyxy
    from ultralytics.utils.roi import _get_npu_roi_packer

    torch.manual_seed(103)
    boxes = torch.rand(19, 2, 4, device="npu").transpose(0, 1)
    pack = _get_npu_roi_packer(boxes.device)
    if pack is None:
        pytest.skip("需要 910B2 和 Triton")
    packed = pack(boxes, (53, 77), dtype, True, False, 1.0)
    assert packed is not None
    xyxy = xywh2xyxy(boxes.to(dtype))
    xyxy *= xyxy.new_tensor([77, 53, 77, 53])
    torch.testing.assert_close(packed[:, 1:], xyxy.reshape(-1, 4).float(), atol=0, rtol=0)
    torch.testing.assert_close(packed[:, 0], torch.arange(2, device="npu").repeat_interleave(19).float())


@pytest.mark.skipif(not IS_ASCEND, reason="需要 NPU")
@pytest.mark.parametrize("scale", [0.03125, 0.25, 1.5])
def test_adaptive_roi_degenerate_boxes_with_spatial_scale(scale):
    """混合正常、零面积和反向框，检查自适应采样对输入特征的梯度。"""
    torch.manual_seed(27)
    features = torch.randn(2, 5, 13, 17, requires_grad=True)
    boxes = torch.tensor([[[2, 3, 5, 8], [3, 6, 3, 9], [3, 7, 1, 6]],
                          [[1, 2, 3, 2], [0, 0, 0, 0], [1, 1, 7, 9]]], dtype=torch.float32) / scale
    reference = roi_align(features, list(boxes.unbind()), (3, 5), scale, -1, True)
    grad = torch.randn_like(reference)
    (expected_grad,) = torch.autograd.grad(reference, features, grad)
    device_features = features.detach().npu().requires_grad_()
    actual = roi_align_batched(device_features, boxes.npu(), (3, 5), scale, -1, True)
    (dx,) = torch.autograd.grad(actual, device_features, grad.npu())
    torch.testing.assert_close(actual.cpu(), reference, atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(dx.cpu(), expected_grad, atol=2e-5, rtol=1e-4)


@pytest.mark.skipif(not IS_ASCEND, reason="需要 NPU")
def test_npu_roi_crop_fixed_boxes_under_hf32(monkeypatch):
    """固定提议框只需训练特征，此时 HF32 设置不影响网格归约。"""
    pytest.importorskip("triton")
    from ultralytics.utils import roi as roi_module

    monkeypatch.setattr(torch.npu.matmul, "allow_hf32", True)
    torch.manual_seed(72)
    features = torch.randn(2, 9, 19, 17, device="npu", requires_grad=True)
    boxes = torch.rand(2, 7, 4, device="npu") * 1.4 - 0.2
    with monkeypatch.context() as patch:
        patch.setattr(roi_module, "_get_npu_crop_grid", lambda: None)
        expected = roi_crop(features, boxes, (7, 5))
    grad = torch.randn_like(expected)
    (expected_dx,) = torch.autograd.grad(expected, features, grad)

    def reject_tensor_fallback(*args):
        pytest.fail("固定框在 HF32 模式下回退到未融合网格。")

    monkeypatch.setattr(roi_module, "_sampling_fraction", reject_tensor_fallback)
    got = roi_crop(features, boxes, (7, 5))
    (dx,) = torch.autograd.grad(got, features, grad)
    torch.testing.assert_close(got, expected, atol=8e-6, rtol=3e-5)
    torch.testing.assert_close(dx, expected_dx, atol=8e-6, rtol=3e-5)


@pytest.mark.skipif(not IS_ASCEND, reason="需要 NPU")
def test_roi_sampling_accepts_fractal_boxes(monkeypatch, request):
    """私有 NZ 存储的逻辑 stride 与物理布局不同，两个融合核都要读取正确坐标。"""
    import torch_npu

    pytest.importorskip("triton")
    previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") == b"enable"
    request.addfinalizer(lambda: setattr(torch.npu.config, "allow_internal_format", previous))
    torch.npu.config.allow_internal_format = True
    monkeypatch.setattr(torch.npu.matmul, "allow_hf32", False)
    torch.manual_seed(71)
    features = torch.randn(2, 5, 14, 18, device="npu", requires_grad=True)
    base = torch.rand(2, 16, 4, device="npu")
    blocked = torch_npu.npu_format_cast(base, 29)
    assert torch_npu.get_npu_format(blocked) == torch_npu.Format.FRACTAL_NZ
    for fn in (lambda f, b: roi_align_batched(f, b, 5, normalized_cxcywh=True), lambda f, b: roi_crop(f, b, 5)):
        actual, reference = fn(features, blocked), fn(features, base)
        grad = torch.randn_like(actual)
        torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-6)
        (dx,) = torch.autograd.grad(actual, features, grad)
        (expected_dx,) = torch.autograd.grad(reference, features, grad)
        torch.testing.assert_close(dx, expected_dx, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("box_shape", [(2, 4), (2, 3, 3), (3, 2, 4)])
def test_roi_align_rejects_invalid_batched_boxes(box_shape):
    with pytest.raises(ValueError, match="同一批次"):
        roi_align_batched(torch.empty(2, 4, 8, 8), torch.empty(box_shape), 3)
