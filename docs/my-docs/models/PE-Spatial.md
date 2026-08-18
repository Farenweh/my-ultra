# PE-Spatial

## 模型概况

PE-Spatial 是强调空间表征的视觉 Transformer。本项目提供 T/S/B/L/G 五档结构、官方 checkpoint 加载和
检测器友好的空间特征输出。T/S/B 使用 patch 16，L/G 使用 patch 14；当前完整 NPU 实测规格为 L/14。

| 规格 | 默认输入 | 输出通道 | stride |
| --- | ---: | ---: | ---: |
| T | 512 | 192 | 16 |
| S | 512 | 384 | 16 |
| B | 512 | 768 | 16 |
| L | 448 | 1024 | 14 |
| G | 448 | 1536 | 14 |

## 直接使用 backbone

```python
import torch
from ultralytics.nn.modules import PESpatial

backbone = PESpatial("l", pretrained=True).eval().to("npu:0")
images = torch.rand(1, 3, 644, 644, device="npu:0")
features = backbone(images)  # [B, 1024, 46, 46]
```

`pretrained=True` 从固定的官方 Hugging Face 仓库加载权重；也可传本地 `.pt` checkpoint 或使用
`pretrained=False`。输入尺寸必须可被对应 patch stride 整除。包装层将 `[0, 1]` 浮点 RGB 映射到 `[-1, 1]`。

## YOLO 接口

在自己的模型 YAML 中使用 `PESpatial` 作为视觉 backbone。选用 L/14 时，将单层特征分别上采样、保留原尺寸和下采样，可得到步长为 7、14、28 的特征层。使用这三层做检测时，可设置 `imgsz=644`。

## NPU 支持

PE-Spatial 使用 interleave 形式的 2D RoPE，不能直接套用 DINOv3 的 half-layout 路径。当前实现会自动选择
保持数学语义的 NPU 算子或 PyTorch 回退，推理和训练均保留。

- [PE-Spatial-L/14 910B2 报告](../npu-opt/优化记录/pe_spatial/pe_spatial_l14_910b2_report.md)
- [结构化基准结果](../npu-opt/优化记录/pe_spatial/pe_spatial_l14_910b2_results.json)
