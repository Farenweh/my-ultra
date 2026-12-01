from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import types

import pytest
import torch


NPU_AVAILABLE = importlib.util.find_spec("torch_npu") is not None and hasattr(torch, "npu") and torch.npu.is_available()


@pytest.mark.skipif(not NPU_AVAILABLE, reason="需要可用的昇腾 NPU")
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_padded_mlp_preserves_features_gradients_and_hooks(dtype):
    from ultralytics.nn.modules.third_party.c_radio_v3.model import Mlp
    from ultralytics.utils.attention import is_ascend_910b

    module = Mlp(128, 480).npu()
    x = torch.randn(4, 1537, 128, device="npu", requires_grad=True)
    if not is_ascend_910b(x):
        pytest.skip("此分块仅对 910B 启用")
    seen = []
    with torch.autocast("npu", dtype=dtype):
        assert module._alignment_padding(x) == 32
        optimized = module(x)
        with module.fc1.register_forward_hook(lambda mod, args, out: seen.append(out.shape[-1])):
            assert module._alignment_padding(x) == 0
            reference = module(x)
    assert seen == [480]
    upstream = torch.randn_like(reference) * 0.01
    params = (x, *module.parameters())
    actual = torch.autograd.grad(optimized, params, upstream)
    expected = torch.autograd.grad(reference, params, upstream)
    for a, b in zip((optimized, *actual), (reference, *expected)):
        assert (a.float() - b.float()).norm() <= 0.012 * b.float().norm()


@pytest.mark.skipif(not NPU_AVAILABLE, reason="需要可用的昇腾 NPU")
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_so400m_mlp_preserves_projection_at_tiling_boundary(dtype):
    from ultralytics.nn.modules.third_party.c_radio_v3.model import Mlp
    from ultralytics.utils.attention import is_ascend_910b

    module = Mlp(1152, 4304).npu().eval()
    x = torch.randn(8, 1610, 1152, device="npu", dtype=dtype)
    if not is_ascend_910b(x):
        pytest.skip("此分块仅对 910B 启用")
    with torch.inference_mode(), torch.autocast("npu", dtype=dtype):
        assert module._alignment_padding(x) == 176
        assert module._alignment_padding(x.new_empty((8, 1800, 1152))) == 0
        optimized = module(x)
        reference = module.fc2(module.act(module.fc1(x)))
        torch.testing.assert_close(optimized, reference, rtol=0, atol=0)


def test_c_radio_v4_attention_cpu_uses_sdpa(monkeypatch):
    from ultralytics.nn.modules.third_party.c_radio_v3 import attention

    monkeypatch.setattr(attention, "CRADIO_V4_ATTENTION_BACKEND", "auto")
    q = torch.randn(2, 17, 16, 72)
    assert attention.select_attention_backend(q, q, q, 16, "v4") == "sdpa"


def test_c_radio_v4_attention_strict_mode_reports_unsupported(monkeypatch):
    from ultralytics.nn.modules.third_party.c_radio_v3 import attention

    monkeypatch.setattr(attention, "CRADIO_V4_ATTENTION_BACKEND", "fusion")
    monkeypatch.setattr(attention, "_supports_npu_fusion_attention", lambda *args: False)
    q = torch.randn(2, 17, 16, 72)
    with pytest.raises(RuntimeError, match="CRADIO_V4_ATTENTION_BACKEND=fusion不支持"):
        attention.select_attention_backend(q, q, q, 16, "v4")


def test_c_radio_v4_attention_stub_preserves_bsnd(monkeypatch):
    from ultralytics.nn.modules.third_party.c_radio_v3 import attention

    calls = []

    def fusion(q, k, v, heads, layout, **kwargs):
        calls.append((q.shape, heads, layout, kwargs))
        output = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=kwargs["scale"]
        ).transpose(1, 2)
        return (output, None, None, None, None, None)

    module = attention.Attention(1152, 16, family="v4")
    monkeypatch.setattr(attention, "CRADIO_V4_ATTENTION_BACKEND", "auto")
    monkeypatch.setattr(attention, "_supports_npu_fusion_attention", lambda *args: True)
    monkeypatch.setattr(attention, "_get_torch_npu", lambda: types.SimpleNamespace(npu_fusion_attention_v3=fusion))
    x = torch.randn(2, 17, 1152, requires_grad=True)
    output = module(x)
    output.square().mean().backward()

    assert calls == [(torch.Size([2, 17, 16, 72]), 16, "BSND", {"scale": 72**-0.5, "keep_prob": 1.0})]
    assert x.grad is not None


def test_c_radio_v4_import_does_not_lock_visible_devices():
    if not NPU_AVAILABLE:
        pytest.skip("需要可用的Ascend NPU")
    script = """
import os
import torch
import ultralytics.nn.modules.third_party.c_radio_v4

os.environ["ASCEND_RT_VISIBLE_DEVICES"] = "1"
x = torch.ones(1, device="npu:0")
print(x.cpu().item())
"""
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=os.getcwd(), capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert "1.0" in result.stdout


@pytest.mark.skipif(not NPU_AVAILABLE, reason="需要可用的Ascend NPU")
@pytest.mark.parametrize(("width", "head_dim"), ((1152, 72), (1280, 80)))
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16, torch.float32))
def test_c_radio_v4_real_npu_fusion_matches_sdpa_forward_backward(width, head_dim, dtype, monkeypatch):
    from ultralytics.nn.modules.third_party.c_radio_v3 import attention

    torch.npu.set_device("npu:0")
    torch.npu.set_compile_mode(jit_compile=False)
    module = attention.Attention(width, 16, family="v4").to(device="npu:0", dtype=dtype)
    source = torch.randn(1, 1610, width, device="npu:0", dtype=dtype)

    def run(policy: str):
        monkeypatch.setattr(attention, "CRADIO_V4_ATTENTION_BACKEND", policy)
        module.zero_grad(set_to_none=True)
        x = source.detach().clone().requires_grad_(True)
        output = module(x)
        loss = output.float().square().mean()
        loss.backward()
        return output.detach(), loss.detach(), x.grad.detach(), module.qkv.weight.grad.detach().clone()

    sdpa = run("sdpa")
    fused = run("auto")
    assert module.head_dim == head_dim
    for actual, expected in zip(fused, sdpa):
        torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@pytest.mark.skipif(not NPU_AVAILABLE, reason="需要可用的Ascend NPU")
def test_c_radio_v4_real_npu_fp32_uses_fusion_and_jit_falls_back(monkeypatch):
    from ultralytics.nn.modules.third_party.c_radio_v3 import attention

    torch.npu.set_device("npu:0")
    q = torch.randn(1, 17, 16, 72, device="npu:0", dtype=torch.float32)
    monkeypatch.setattr(attention, "CRADIO_V4_ATTENTION_BACKEND", "auto")
    assert attention.select_attention_backend(q, q, q, 16, "v4") == "fusion"

    monkeypatch.setattr(attention, "_ascend_jit_compile_enabled", lambda: True)
    assert attention.select_attention_backend(q, q, q, 16, "v4") == "sdpa"
