import torch
from torch import nn

from ultralytics.utils.torch_utils import ModelEMA


def test_ema_fallback_copies_nonpersistent_buffers(monkeypatch):
    """私有格式触发 foreach 回退时，DDP 非持久化 buffer 仍应与模型同步。"""
    model = nn.Linear(2, 2)
    model.register_buffer("_ultralytics_ddp_buffer_align_pad_0", torch.zeros(8), persistent=False)
    model.register_buffer("temporary_counter", torch.tensor(0), persistent=False)
    ema = ModelEMA(model)
    model._ultralytics_ddp_buffer_align_pad_0.fill_(3)
    model.temporary_counter.fill_(7)
    assert "_ultralytics_ddp_buffer_align_pad_0" not in model.state_dict()

    def unsupported(*args, **kwargs):
        raise RuntimeError("模拟私有格式不支持 foreach")

    monkeypatch.setattr(torch, "_foreach_lerp_", unsupported)
    ema.update(model)
    assert ema._foreach_update_disabled
    torch.testing.assert_close(ema.ema._ultralytics_ddp_buffer_align_pad_0, torch.full((8,), 3.0))
    assert int(ema.ema.temporary_counter) == 7
    model._ultralytics_ddp_buffer_align_pad_0.fill_(4)
    model.temporary_counter.fill_(8)
    ema.update(model)
    torch.testing.assert_close(ema.ema._ultralytics_ddp_buffer_align_pad_0, torch.full((8,), 4.0))
    assert int(ema.ema.temporary_counter) == 8
