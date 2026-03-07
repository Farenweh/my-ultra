from __future__ import annotations

from copy import deepcopy
import os
import subprocess
import sys

import pytest
import torch

from ultralytics.nn.modules import utils as module_utils
from ultralytics.nn.modules.transformer import MSDeformAttn


def test_nn_modules_import_defers_mmcv_operator_import():
    """导入模型模块时不加载 MMCV 算子，首次请求快路径时才尝试导入。"""
    script = """
import importlib.abc
import sys
import torch

attempts = []

class MMCVImportGuard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "mmcv" or fullname.startswith("mmcv."):
            attempts.append(fullname)
            raise ImportError("测试阻止实际加载 MMCV")

assert not any(name == "mmcv" or name.startswith("mmcv.") for name in sys.modules), "检查前不应加载 MMCV"
sys.meta_path.insert(0, MMCVImportGuard())

from ultralytics.nn.modules import utils as module_utils

assert not attempts, f"导入模型模块时不应加载 MMCV：{attempts}"
print("MMCV 惰性导入检查通过")
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=os.getcwd(),
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "MMCV 惰性导入检查通过" in result.stdout


def test_msda_fastpath_cache_is_instance_local_and_autograd_safe():
    _spatial_metadata = pytest.importorskip("mmcv.ops.msda_npu")._spatial_metadata

    module = MSDeformAttn(d_model=32, n_levels=2, n_heads=4, n_points=4)
    copied_module = deepcopy(module)
    assert copied_module._msda_fastpath_cache is not module._msda_fastpath_cache

    with torch.inference_mode():
        copied_tensors = _spatial_metadata(
            ((4, 4), (2, 2)), torch.device("cpu"), copied_module._msda_fastpath_cache
        )

    assert not module._msda_fastpath_cache
    assert len(copied_module._msda_fastpath_cache) == 1
    assert all(not torch.is_inference(tensor) for tensor in copied_tensors)
    assert all(tensor.dtype == torch.int32 for tensor in copied_tensors)
    assert copied_tensors[1].tolist() == [0, 16]
    tensor_metadata = _spatial_metadata(torch.tensor([[4, 4], [2, 2]]), torch.device("cpu"))
    assert all(torch.equal(actual, expected) for actual, expected in zip(tensor_metadata, copied_tensors))

    value = torch.ones(1, requires_grad=True)

    class SaveForBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, tensor, metadata):
            ctx.save_for_backward(metadata)
            return tensor

        @staticmethod
        def backward(ctx, grad):
            return grad, None

    SaveForBackward.apply(value, copied_tensors[0]).sum().backward()
    assert value.grad is not None

    cached_tensors = _spatial_metadata(
        ((4, 4), (2, 2)), torch.device("cpu"), copied_module._msda_fastpath_cache
    )
    assert all(cached is original for cached, original in zip(cached_tensors, copied_tensors))
    replacement = _spatial_metadata(
        ((8, 8), (4, 4)), torch.device("cpu"), copied_module._msda_fastpath_cache
    )
    assert all(new is not old for new, old in zip(replacement, copied_tensors))
    assert len(copied_module._msda_fastpath_cache) == 1

    copied_module.to(dtype=torch.float16)
    assert not copied_module._msda_fastpath_cache



@pytest.mark.skipif(not module_utils.IS_ASCEND, reason="需要昇腾 NPU")
@pytest.mark.parametrize("shapes,queries", [([(4, 4)], 7), ([(4, 4), (2, 2)], 37)])
def test_one_npu_entry_for_any_number_of_levels(monkeypatch, shapes, queries):
    """模型只向公共 MSDA 入口传尺度维，坐标和权重保持 FP32。"""
    from mmcv import ops

    calls = []
    original = ops.multi_scale_deformable_attn_npu

    def record(value, spatial, loc, weights, **kwargs):
        calls.append((loc.shape, weights.dtype, loc.dtype))
        return original(value, spatial, loc, weights, **kwargs)

    monkeypatch.setattr(ops, "multi_scale_deformable_attn_npu", record)
    value = torch.randn(1, sum(h*w for h,w in shapes), 2, 8, device="npu", dtype=torch.bfloat16, requires_grad=True)
    loc = torch.rand(1, queries, 2, len(shapes)*4, 2, device="npu", requires_grad=True)
    weights = torch.rand(*loc.shape[:-1], device="npu", requires_grad=True)
    y = module_utils.multi_scale_deformable_attn_pytorch(value, shapes, loc, weights)
    assert calls == [((1, queries, 2, len(shapes), 4, 2), torch.float32, torch.float32)]
    assert y.dtype == value.dtype
    assert all(g.isfinite().all() for g in torch.autograd.grad(y.sum(), (value, loc, weights)))
