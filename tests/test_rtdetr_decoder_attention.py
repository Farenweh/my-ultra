"""覆盖 RT-DETR 去噪掩码在昇腾训练中的注意力和梯度语义。"""

import pytest
import torch

from ultralytics.nn.modules.transformer import _DecoderSelfAttention


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="需要昇腾设备")
@pytest.mark.parametrize("dtype,tolerance", [(torch.float16, 0.001), (torch.bfloat16, 0.007)])
@pytest.mark.parametrize("bias", [True, False])
def test_decoder_boolean_mask_matches_mha(dtype, tolerance, bias):
    torch.manual_seed(47)
    device = torch.device("npu", torch.npu.current_device())
    reference = torch.nn.MultiheadAttention(64, 4, batch_first=True, bias=bias).to(device)
    attention = _DecoderSelfAttention(64, 4, batch_first=True, bias=bias).to(device)
    attention.load_state_dict(reference.state_dict())
    query = torch.randn(2, 37, 64, device=device, requires_grad=True)
    value = torch.randn_like(query, requires_grad=True)
    dy = torch.randn_like(query)
    groups = torch.arange(37, device=device) // 8
    mask = (groups[:, None] != groups[None, :]).T
    mask[0] = True

    def run(module):
        with torch.autocast("npu", dtype=dtype):
            y, weights = module(query, query, value, need_weights=False, attn_mask=mask)
        assert weights is None
        return (y, *torch.autograd.grad(y, (query, value, *module.parameters()), dy))

    for actual, expected in zip(run(attention), run(reference)):
        expected = expected.float()
        relative = (actual.float() - expected).norm() / expected.norm().clamp_min(1e-10)
        assert relative.item() < tolerance
    with torch.no_grad():
        if bias:
            reference.out_proj.bias.fill_(0.125)
        attention.load_state_dict(reference.state_dict())
        with torch.autocast("npu", dtype=dtype):
            output, _ = attention(query, query, value, need_weights=False, attn_mask=mask)
        torch.testing.assert_close(output[:, 0].cpu(), torch.full_like(output[:, 0].cpu(), 0.125 if bias else 0.0), rtol=0, atol=0)


def test_decoder_attention_cpu_preserves_mask_and_weights():
    torch.manual_seed(97)
    attention = _DecoderSelfAttention(32, 4, batch_first=True)
    reference = torch.nn.MultiheadAttention(32, 4, batch_first=True)
    reference.load_state_dict(attention.state_dict())
    x = torch.randn(2, 11, 32)
    mask = torch.randn(11, 11)
    for actual, expected in zip(attention(x, x, x, attn_mask=mask), reference(x, x, x, attn_mask=mask)):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
