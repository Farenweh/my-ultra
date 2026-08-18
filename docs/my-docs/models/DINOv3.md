# DINOv3

## 模型概况

DINOv3ViT 是 DINOv3 Vision Transformer 的检测 backbone 包装，保留 2D RoPE，并将最后一层 patch token
输出为空间特征图。结构支持 `s`、`sp`、`b`、`l`、`lp`、`hp` 和 `7b`，patch stride 为 16；当前本地
预训练权重目录映射主要面向 `l` 规格。

## 直接使用 backbone

```python
import torch
from ultralytics.nn.modules import DINOv3ViT

backbone = DINOv3ViT("l", pretrained="./weights").eval().to("npu:0")
images = torch.rand(1, 3, 640, 640, device="npu:0")
features = backbone(images)  # [B, 1024, 40, 40]
```

`l` 规格的 `pretrained` 可以是包含预期文件名的权重目录。其他规格可传显式权重 URL、用 `True` 请求上游默认权重或用 `False` 随机初始化。

`forward()` 和 `forward_sequence()` 都接收 `[0, 1]` 浮点 RGB。默认使用 LVD-1689M 对应的 ImageNet 统计量，随机初始化后再加载参数时也适用。
显式 URL 的文件名含 `sat493m` 或对应官方哈希时，使用 [SAT-493M 统计量](https://github.com/facebookresearch/dinov3#image-transforms)。
若调用方已经标准化，或使用无法从文件名识别的自定义预处理，可传 `normalize=False` 自行处理。

## RT-DETR 接口

在自己的 RT-DETR 模型 YAML 中，可将 `DINOv3ViT` 的空间特征送入 `RoPEViT` 或 `C3k2`，再连接 `RTDETRDecoder`。直接输入的高度和宽度应为 16 的倍数。

## NPU 支持

DINOv3 的 2D RoPE 会根据设备、dtype、张量形状和梯度状态自动选择安全实现。Ascend 快路径保持可训练性，
条件不满足时回退 PyTorch，不修改模型公开接口。

- [DINOv3 2D RoPE 910B2 报告](../npu-opt/优化记录/dinov3_rope/dinov3_rope_910b2_report.md)
- 上游代码及许可位于 `ultralytics/nn/modules/third_party/dinov3/`。
