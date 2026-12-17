"""检查预训练视觉骨干的输入、原图分支和模型重建。"""

from copy import deepcopy

import pytest
import torch
from torch import nn

from ultralytics.nn.modules import DINOv2, DINOv3ViT, TorchVision, backbone
from ultralytics.nn.tasks import DetectionModel, load_checkpoint


class _EchoViT(nn.Module):
    """返回实际送入 ViT 的张量，避免单元测试下载权重。"""

    def __init__(self, **kwargs):
        super().__init__()
        self.rope_embed = nn.Identity()

    def get_intermediate_layers(self, x, n, reshape):
        assert n == 1
        return [x if reshape else x.flatten(2).transpose(1, 2)]


@pytest.fixture
def fake_backbones(monkeypatch):
    import torchvision

    monkeypatch.setattr(backbone, "dinov2_vits14", _EchoViT)
    monkeypatch.setattr(backbone, "dinov3_vits16", _EchoViT)
    monkeypatch.setattr(backbone, "dinov3_vitl16", _EchoViT)

    def factory(*args, **kwargs):
        return nn.Sequential(nn.Identity())

    if hasattr(torchvision.models, "get_model"):
        monkeypatch.setattr(torchvision.models, "get_model", factory)
    else:
        monkeypatch.setattr(torchvision.models, "resnet18", factory)


def _imagenet(x):
    return (x - x.new_tensor([0.485, 0.456, 0.406])[:, None, None]) / x.new_tensor([0.229, 0.224, 0.225])[:, None, None]


@pytest.mark.parametrize("cls", [DINOv2, DINOv3ViT])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_dino_normalizes_once_for_both_outputs(fake_backbones, cls, dtype):
    model = cls("s", pretrained=True).to(dtype)
    x = torch.rand(2, 3, 112, 224, dtype=dtype, requires_grad=True)
    original = x.detach().clone()
    expected = _imagenet(original)
    features = model(x)
    torch.testing.assert_close(features, expected)
    torch.testing.assert_close(model.forward_sequence(x), expected.flatten(2).transpose(1, 2))
    torch.testing.assert_close(x, original)
    features.sum().backward()
    torch.testing.assert_close(x.grad, 1 / x.new_tensor([0.229, 0.224, 0.225])[:, None, None].expand_as(x))
    assert not model.input_norm.state_dict()
    torch.testing.assert_close(cls("s", pretrained=True, normalize=False)(x), original)
    # 低精度验证结束后转回 FP32，均值和标准差也应完整恢复。
    torch.testing.assert_close(model.float()(original.float()), _imagenet(original.float()), rtol=0, atol=0)


def test_dinov3_satellite_statistics(fake_backbones):
    model = DINOv3ViT("l", "file:///tmp/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth")
    x = torch.rand(1, 3, 32, 48)
    mean = x.new_tensor([0.430, 0.411, 0.296])[:, None, None]
    std = x.new_tensor([0.213, 0.156, 0.143])[:, None, None]
    torch.testing.assert_close(model(x), (x - mean) / std)


def test_torchvision_preserves_split_input_and_untrained_model(fake_backbones):
    x = torch.rand(1, 3, 32, 48)
    raw, features = TorchVision("resnet18", truncate=0, split=True)(x)
    assert raw is x
    torch.testing.assert_close(features, _imagenet(x))
    torch.testing.assert_close(TorchVision("resnet18", weights=None, truncate=0)(x), x)
    torch.testing.assert_close(TorchVision("resnet18", normalize=False, truncate=0)(x), x)


@pytest.mark.parametrize(
    ("name", "args"),
    [("DINOv2", ["s"]), ("DINOv3ViT", ["s", True, 2]), ("TorchVision", [3, "resnet18", "DEFAULT", True, 0])],
)
def test_backbone_checkpoint_inference_and_rebuild(fake_backbones, tmp_path, name, args):
    cfg = {
        "nc": 1,
        "backbone": [[-1, 1, "nn.Identity", []], [-1, 1, name, args]],
        "head": [[[0, 1], 1, "Concat", [1]]],
    }
    model = DetectionModel(cfg, verbose=False)
    path = tmp_path / "model.pt"
    torch.save({"ema": model.half()}, path)
    loaded, _ = load_checkpoint(path)
    rebuilt = DetectionModel(deepcopy(loaded.yaml), verbose=False)
    rebuilt.load(loaded, verbose=False)

    x = torch.rand(1, 3, 112, 224)
    expected = torch.cat([x, _imagenet(x)], dim=1)
    torch.testing.assert_close(loaded(x), expected, rtol=0, atol=0)
    torch.testing.assert_close(rebuilt(x), expected, rtol=0, atol=0)
