# 自定义模型索引

当前分支新增了一个完整视觉定位模型和六种可组合到检测器中的视觉 backbone。

| 模型 | 类型 | 主要入口 | NPU 状态 |
| --- | --- | --- | --- |
| [LocateAnything](./LocateAnything.md) | 视觉语言定位模型 | `from ultralytics import LocateAnything` | 8×910B2 推理、验证和训练路径 |
| [DINOv2](./DINOv2.md) | ViT backbone | `DINOv2` | 原生 PyTorch/NPU 路径 |
| [DINOv3](./DINOv3.md) | RoPE ViT backbone | `DINOv3ViT` | 2D RoPE 快路径已实测 |
| [SigLIP2](./SigLIP2.md) | NaFlex ViT backbone | `SigLIP2So400M` | NPU 训推接口已覆盖 |
| [PE-Spatial](./PE-Spatial.md) | 空间视觉 backbone | `PESpatial` | L/14 与 RoPE 快路径已实测 |
| [C-RADIOv3](./C-RADIOv3.md) | 多分辨率视觉 backbone | `CRADIOv3` | L/16 已在 910B2 实测 |
| [C-RADIOv4](./C-RADIOv4.md) | 多分辨率视觉 backbone | `CRADIOv4` | SO400M/16 已在 910B2 实测 |

## 通用检测接口

可在自己的模型 YAML 中指定上述 backbone 并连接检测头，再将配置路径传给 `YOLO` 或 `RTDETR`。如果 backbone 位于第 0 层，训练时可设置 `freeze=1` 只训练后续检测 neck/head。各模型的输入步长、权重和可用规格见对应页面。

## 输入标准化

检测器和下列包装层都接收 **RGB 顺序、BCHW 格式、取值在 `[0, 1]` 的浮点图像**。普通图片由训练、验证或推理入口完成通道转换和像素缩放。直接传张量时由调用方保证上述格式。不要再对整张图做 ImageNet 标准化，否则会重复变换，还会影响 DEIMv2 等模型的原图分支。

| 包装层 | 在进入视觉编码器前执行的变换 |
| --- | --- |
| [DINOv2](https://github.com/facebookresearch/dinov2/blob/main/dinov2/data/transforms.py) 和 [DINOv3 LVD-1689M](https://github.com/facebookresearch/dinov3#image-transforms) | ImageNet 标准化，RGB 均值为 `(0.485, 0.456, 0.406)`，标准差为 `(0.229, 0.224, 0.225)` |
| [SigLIP2](https://huggingface.co/google/siglip2-so400m-patch16-naflex/blob/main/preprocessor_config.json) 和 [PE-Spatial](https://github.com/facebookresearch/perception_models/blob/main/core/vision_encoder/transforms.py) | `2 * x - 1`，映射到 `[-1, 1]` |
| [C-RADIOv3 和 v4](https://github.com/NVlabs/RADIO) | 从 checkpoint 的 `input_conditioner` 加载均值和标准差，随机初始化时使用 OpenAI CLIP 的统计量 |
| TorchVision 图像分类骨干 | 使用所选权重声明的均值和标准差，如 [ResNet18 DEFAULT](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) 使用 ImageNet 统计量。`weights=None` 时不变换 |

直接调用 DINO 或 TorchVision 包装层时，如果上游已经按相应权重的要求完成标准化，可显式设置 `normalize=False` 避免重复处理。
