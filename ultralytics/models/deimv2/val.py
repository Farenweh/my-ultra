# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import torch
import torch.distributed as dist

from ultralytics.models.detr.val import DETRValidator
from ultralytics.utils.torch_utils import unwrap_model


class DEIMv2Validator(DETRValidator):
    """训练期验证复用同一次前向的完整分布监督和普通预测。"""

    _full_loss = False

    def __call__(self, trainer=None, model=None, **kwargs):
        """在训练期验证 DEIMv2 时按完整训练目标计算损失。"""
        self._full_loss = trainer is not None
        if not self._full_loss:
            return super().__call__(trainer, model, **kwargs)

        device = trainer.device
        self._distributed_loss = dist.is_available() and dist.is_initialized() and trainer.world_size > 1
        self._loss_steps = len(self.dataloader)
        if self._distributed_loss:
            steps = torch.tensor(self._loss_steps, device=device, dtype=torch.long)
            dist.all_reduce(steps, op=dist.ReduceOp.MAX)
            self._loss_steps = int(steps.item())
        # 验证去噪对标签和框加随机扰动，退出时恢复训练随机数状态。
        devices = [] if device.type == "cpu" else [device]
        with torch.random.fork_rng(devices=devices, device_type=device.type):
            return super().__call__(trainer, model, **kwargs)

    def _forward_batch(self, model, batch, *, augment=False):
        if not self._full_loss:
            return super()._forward_batch(model, batch, augment=augment)
        targets = unwrap_model(model)._prepare_targets(batch)
        batch["gt_groups"] = targets["gt_groups"]
        return model(batch["img"], batch=targets, augment=augment, full_loss=True)

    def _batch_loss(self, model, batch, preds):
        if not self._full_loss:
            return super()._batch_loss(model, batch, preds)
        return unwrap_model(model).loss(batch, preds, distributed_loss=self._distributed_loss)[1]

    def _loss_batch_count(self) -> int:
        if not self._full_loss or not self._distributed_loss:
            return super()._loss_batch_count()
        # 各 rank 验证批次数可能不同，缺少批次的 rank 用零计数继续参与 GT 和匹配数归约。
        for _ in range(self._loss_steps - len(self.dataloader)):
            dist.all_reduce(torch.zeros(2, device=self.device, dtype=torch.float32))
        return self._loss_steps
