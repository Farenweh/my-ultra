"""用未修改的 CANN 算子库对照统一入口的输出与三路梯度。"""
import argparse
import ctypes as ct
import json
from pathlib import Path

import torch
import torch_npu

from mmcv.ops import multi_scale_deformable_attn_npu

PTR = ct.c_void_p
DIM = ct.c_int64
BASE = ct.CDLL("libnnopbase.so")
OFFICIAL = ct.CDLL("libopapi_nn.so")
BASE.aclCreateTensor.restype = PTR
BASE.aclCreateTensor.argtypes = [
    ct.POINTER(DIM), ct.c_uint64, ct.c_int, ct.POINTER(DIM), DIM,
    ct.c_int, ct.POINTER(DIM), ct.c_uint64, PTR,
]
BASE.aclDestroyTensor.argtypes = [PTR]


def descriptor(tensor):
    """为连续 ND 张量建立 ACL 描述，data_ptr 已包含视图偏移。"""
    assert tensor.is_contiguous()
    dims = (DIM * tensor.ndim)(*tensor.shape)
    strides = (DIM * tensor.ndim)(*tensor.stride())
    acl_dtype = {torch.float32: 0, torch.int32: 3}[tensor.dtype]
    desc = BASE.aclCreateTensor(dims, tensor.ndim, acl_dtype, strides, 0, 2, dims, tensor.ndim, tensor.data_ptr())
    if not desc:
        raise RuntimeError("创建 ACL 张量失败")
    return desc


def invoke(name, tensors):
    descriptors = []
    try:
        for tensor in tensors:
            descriptors.append(descriptor(tensor))
        workspace_size, executor = ct.c_uint64(), PTR()
        prepare = getattr(OFFICIAL, name + "GetWorkspaceSize")
        prepare.argtypes = [PTR] * len(tensors) + [ct.POINTER(ct.c_uint64), ct.POINTER(PTR)]
        status = prepare(*descriptors, ct.byref(workspace_size), ct.byref(executor))
        if status:
            raise RuntimeError(f"{name} 申请工作区失败，状态码 {status}")
        workspace = torch.empty(workspace_size.value, dtype=torch.uint8, device=tensors[0].device)
        launch = getattr(OFFICIAL, name)
        launch.argtypes = [PTR, ct.c_uint64, PTR, PTR]
        status = launch(workspace.data_ptr(), workspace_size, executor, torch.npu.current_stream().npu_stream)
        if status:
            raise RuntimeError(f"{name} 提交失败，状态码 {status}")
        torch.npu.synchronize()
    finally:
        for desc in descriptors:
            BASE.aclDestroyTensor(desc)


def compare(shapes, batch, queries, dtype, sampling_dtype):
    sizes = [h * w for h, w in shapes]
    value = torch.randn(batch, sum(sizes), 8, 32, device="npu", dtype=dtype).requires_grad_()
    loc = (torch.rand(batch, queries, 8, len(shapes), 4, 2, device="npu") * 1.2 - .1).to(sampling_dtype)
    loc[:, :2] = .42
    loc.requires_grad_()
    weights = torch.rand(*loc.shape[:-1], device="npu", dtype=sampling_dtype).requires_grad_()
    dy = torch.randn(batch, queries, 256, device="npu", dtype=dtype)
    spatial = torch.tensor(shapes, device="npu", dtype=torch.int32)
    offsets = torch.tensor([sum(sizes[:i]) for i in range(len(sizes))], device="npu", dtype=torch.int32)
    inputs = [value.detach().float(), spatial, offsets, loc.detach().float(), weights.detach().float()]
    result = torch.empty_like(dy, dtype=torch.float32)
    grad_buffers = [torch.empty_like(t) for t in (inputs[0], inputs[3], inputs[4])]
    invoke("aclnnMultiScaleDeformableAttnFunction", [*inputs, result])
    invoke("aclnnMultiScaleDeformableAttentionGrad", [*inputs, dy.float(), *grad_buffers])
    out = multi_scale_deformable_attn_npu(value, shapes, loc, weights)
    grads = torch.autograd.grad(out, (value, loc, weights), dy)
    record = {"特征": str(dtype), "采样参数": str(sampling_dtype), "批量": batch, "查询": queries, "尺度": shapes}
    for name, actual, reference, expected_dtype in zip(
        ("输出", "特征梯度", "坐标梯度", "权重梯度"), (out, *grads), (result, *grad_buffers),
        (dtype, dtype, sampling_dtype, sampling_dtype),
    ):
        assert actual.dtype == expected_dtype
        ref = reference.to(actual.dtype).float()
        error = actual.detach().float() - ref
        relative = (error.norm() / ref.norm().clamp_min(1e-12)).item()
        record[name] = {"相对L2": relative, "最大绝对误差": error.abs().max().item()}
        assert relative < {torch.float32: 2e-5, torch.float16: 2e-4, torch.bfloat16: 8e-4}[expected_dtype], record
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    torch.manual_seed(527)
    torch.npu.manual_seed(527)
    rows = []
    for shapes, batch, queries in (([(40, 40)], 4, 503), ([(1, 2051)], 4, 503), ([(40, 40)], 4, 25600),
                                   ([(80, 80), (40, 40), (20, 20)], 16, 500)):
        for feat in (torch.float16, torch.bfloat16):
            for sampling in (torch.float32, feat):
                row = compare(shapes, batch, queries, feat, sampling)
                rows.append(row)
                args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
                print(f"通过，尺度数 {len(shapes)}，查询 {queries}，特征 {feat}，采样 {sampling}", flush=True)
