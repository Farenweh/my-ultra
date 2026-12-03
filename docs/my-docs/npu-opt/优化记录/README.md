# Ascend 910B2 优化记录

本目录集中保存本项目在 Ascend 910B2 上形成的自研基准、诊断探针、结构化结果和测评报告。`docs/my-docs/npu-opt/框架特性/`、`docs/my-docs/npu-opt/npu亲和算子与操作/` 与 `docs/my-docs/npu-opt/torch-compile/` 继续保存上游参考资料，不与实测记录混放。

## 记录索引

| 主题 | 时间 | 状态 | 报告 | 结构化结果 |
| --- | --- | --- | --- | --- |
| DINOv3 ViT-L 与 C-RADIOv4 SO400M 检测骨干 | 2026-12-01 | 关闭梯度检查点的纯推理、解冻训练和单机八卡检测验证 | [大分辨率骨干优化](./检测模型训练/报告/vit_backbones_910b2.md) | 报告内记录 |
| BF16 SyncBatchNorm 与 DDP 测速故障 | 2026-11-28 | CANN BF16 前向补丁已撤回，历史双卡数值、短训和故障注入结果 | [定位与验证](./检测模型训练/报告/syncbn_bf16_910b2.md) | [JSON](./检测模型训练/结果/syncbn_bf16_910b2.json) |
| 四模型的私有格式与每卡批量 | 2026-11-28 | FP16 同卡开关对照、COCO128 训练吞吐和 RT-DETR-L 算子采集 | [批量与私有格式](./检测模型训练/报告/four_detectors_internal_format_910b2.md) | [JSON](./检测模型训练/结果/four_detectors_internal_format_910b2.json) |
| YOLO26-L、RT-DETR-L 及两种冻结 DINOv3-L 检测器 | 2026-11-27 | 单卡交错计时、每卡批量与存储格式对照、真实训练器和 HCCL 双卡短训 | [四模型训练报告](./检测模型训练/报告/four_detectors_910b2.md) | [JSON](./检测模型训练/结果/four_detectors_910b2.json) |
| CANN 统一 MSDA | 2026-11-27 | 单尺度和三尺度共用入口，含 910B2 上 FP16、BF16 精度和 RT-DETR-L 整步复测。 | [对比报告](采样算子/msda_cann_910b2.md) | [JSON](采样算子/msda_cann_910b2.json) |
| MSDA / RoIAlign / RoICrop 训练优化 | 2026-11-27 | 910B2 上 RT-DETR-L 整步吞吐提升 2.84%，密集 MSDA 加速 1.86×，密集 RoICrop 加速 5.92× | [采样算子报告](./采样算子/sampling_910b2_report.md) | [JSON](./采样算子/sampling_910b2_results.json) |
| YOLO11-L / RT-DETR-L 训练优化 | 2026-07-31 至 2026-08-02 | 6 项训练优化和 1 项 MSDA 正确性修复已进入代码 | [训练优化报告](./检测模型训练/报告/yolo11l_rtdetr_910b2_training_optimization_report.md) | [JSON](./检测模型训练/结果/yolo11l_rtdetr_910b2_results.json) |
| PE-Spatial 全系列接入与 L/14 NPU 优化 | 2026-08-07 | 五档结构已接入；L/14 官方权重和 RoPE 快路径已验证 | [PE-Spatial 报告](./pe_spatial/pe_spatial_l14_910b2_report.md) | [JSON](./pe_spatial/pe_spatial_l14_910b2_results.json) |
| C-RADIOv3 全系列接入与 L/16 NPU 优化 | 2026-08-07、2026-08-14 | 四档结构已接入；L/16 官方权重、CPE 缓存、Fusion Attention v3 及 FP32 已验证 | [C-RADIOv3 报告](./c_radio_v3/c_radio_v3_l16_910b2_report.md) | [JSON](./c_radio_v3/c_radio_v3_l16_910b2_results.json) |
| C-RADIOv4 接入与 SO400M/16 NPU 优化 | 2026-08-14 | SO400M/H 已接入；SO400M 官方权重、动态尺寸、DDP、Fusion Attention v3 及 FP32 已验证 | [C-RADIOv4 报告](./c_radio_v4/c_radio_v4_so400m_910b2_report.md) | [JSON](./c_radio_v4/c_radio_v4_so400m_910b2_results.json) |
| LocateAnything-3B NPU 推理优化 | 2026-08-17、2026-08-18 | 8卡 batch=8 提升 29.24%，batch=128 安全优化提升 6.38%，退化长尾批缩短 29.92% | [LocateAnything 报告](./locateanything/locateanything_3b_910b2_report.md) | [JSON](./locateanything/locateanything_3b_910b2_results.json) |
| Conv-BN-ReLU 图化，CANN 9.1.0-beta.3 | 2026-07-30 | 历史环境；手动 graphed callables 有收益 | [历史报告](./torch_compile/报告/conv_bn_relu_910b2_benchmark_report.md) | 报告内记录 |
| Conv-BN-ReLU 编译，CANN 9.1.0 / Triton-Ascend 3.2.2 | 2026-08-02 | 正式版原始栈下 Inductor 不可用 | [正式版复测](./torch_compile/报告/conv_bn_relu_cann_9.1.0_triton_ascend_3.2.2_report.md) | 报告内记录 |
| reduce-overhead 临时兼容实验 | 2026-08-03 | 20M Conv 成功；YOLO11-L 失败；RT-DETR-L 中止；实现已撤回 | [终止实验报告](./torch_compile/报告/reduce_overhead_conv_yolo_rtdetr_910b2_20260803.md) | [JSON](./torch_compile/结果/reduce_overhead_conv_yolo_rtdetr_910b2_20260803.json) |

## 目录说明

- `检测模型训练/脚本/`：YOLO11-L、RT-DETR-L 单卡和 DDP 完整训练 step 基准，以及 NPU 利用率采样器。
- `检测模型训练/结果/`：检测模型逐项优化的结构化数据。
- `torch_compile/基准/`：Conv-BN-ReLU、Eager DVM 和 YOLO NPUGraph 基准。
- `torch_compile/探针/`：用于隔离诊断 DVM、Triton 和 worker 行为的最小程序。
- `pe_spatial/`：PE-Spatial-L/14 的 Ascend RoPE 消融、真实权重结果和两卡 DDP smoke。
- `c_radio_v3/`：C-RADIOv3-L/16 的原生安全实现验证、CPE/attention 消融和两卡 DDP smoke。
- `c_radio_v4/`：C-RADIOv4-SO400M/16 的安全加载、动态输入、CPE/attention 消融和两卡 DDP smoke。
- `locateanything/`：LocateAnything-3B 的固定revision NPU算子探针、8卡batch=8/128基准和撤回实验记录。
- 各主题的报告文件保存人工审计结论；报告中的提交 SHA 均表示测试时的历史快照，不使用当前分支头回填。

## 当前建议

- 在 NPU 上训练时，取消设置 `USE_ASCEND_INTERNAL_FORMAT` 即可启用启动测速。训练器在 AutoBatch 和数据加载器确定每卡批量后，用同一批带标注的样本、当前模型、冻结层及 AMP 精度比较两种格式。日志给出开关各自的毫秒数和最终选择。设为 `0` 强制关闭，设为 `1` 强制开启，两者都直接跳过测速。在 Python 中可于调用 `model.train()` 前修改 `os.environ`。
- 单卡对每种格式预热 4 个微步，取随后 5 个微步的中位数，按梯度累积次数摊分优化器和 EMA 更新耗时。
- 多卡测速使用本次训练的全部 rank 和 HCCL 通信组。每个 rank 从自己的数据分片复制一个批次，在两种格式下重放，临时模型与正式模型使用同一套 DDP 包装、梯度 bucket 和未使用参数配置。每个计时窗口都按配置的梯度累积次数完整执行前向、反向、梯度通信、优化器和 EMA 更新。Eager DDP 在累积的最后一个微步同步，编译模式沿用正式训练的逐步同步策略。
- 多卡先预热至少 4 个微步并完成整个累积窗口，再测至少 3 个完整窗口，覆盖至少 5 个微步。每个窗口取最慢 rank 的耗时，除以累积次数，再取各窗口的中位数。计时从已经预处理好的本地批次开始。磁盘读取、数据增强以及学习率和累积次数的启动预热在计时之外。
- 两种格式均测速成功后，关闭耗时低于开启耗时的 98% 时选关闭，否则选开启。数据准备、任一候选测速或检查失败时，训练启动立即报错退出。多卡测速报错时中止 HCCL 通信组。
- 两种格式的有效计时保存在代码根目录的 `.cache/npu_format/`。启动或断点恢复时，按模型结构、实际批量、精度、梯度累积、选定的优化器和各 rank 使用的设备及运行时匹配。只修改数据路径、随机种子或轮数时，只要实际执行配置匹配即可复用。未命中时使用独立数据 worker、随机状态和临时权重重新测速。显式指定的格式在所有 rank 生效，互相冲突的设置会报错。
- 多卡启动测速期间，各 rank 通过 CPU store 汇总候选准备和数值检查结果。若 rank 卡在设备调用或 HCCL 内，独立进程会记录格式、rank 和最后一个测速阶段，终止该 worker，交由分布式启动器回收作业。无进展时限默认为 300 秒，可用 `ULTRALYTICS_NPU_FORMAT_TIMEOUT` 调整。
- 910B2、CANN 9.2.0 上，双卡 YOLO26-L 在每卡 4 张、FP16、累积 2 次时自动选了关闭。用相同的 COCO128 样本顺序分别强制开关，正式训练微步中位耗时为关闭 169.47 ms、开启 232.78 ms。BF16 SyncBatchNorm 的历史验证见[定位与验证](./检测模型训练/报告/syncbn_bf16_910b2.md)。
- YOLO11-L 沿用既有 Eager、`TASK_QUEUE_ENABLE=2`、私有格式和 FP16 配置。YOLO26-L、RT-DETR-L 及两种冻结 DINOv3-L 检测器可按每卡批量和数值要求选择存储格式，见[四模型训练报告](./检测模型训练/报告/four_detectors_910b2.md)。
- 固定 shape 的孤立 Conv-BN-ReLU 块可以参考历史报告评估 NPUGraph，但不能把微基准收益直接外推到完整检测模型。
- 当前代码未保留 2026-08-03 的临时 Inductor 兼容层，不应在 YOLO11-L 或 RT-DETR-L 生产训练中启用 `reduce-overhead`。

## 使用约定

- 从仓库根目录运行脚本，显式传入 `--output`，不要把生成数据写回本目录后覆盖历史结果。
- TaskQueue、可见设备和编译 cache 必须在导入 TorchNPU 前由独立进程设置。
- 对图编译结果同时检查 loss、梯度、参数、BN running stats 和 optimizer state；只有时延下降不能视为训练可用。
