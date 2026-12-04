"""验证 DEIMv2 检测头的训练、空目标和推理入口。"""

from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from tests.rtdetr_helpers import detection_batch, run_gloo_workers, tiny_rtdetr
from ultralytics import DEIMv2, RTDETR, YOLO
from ultralytics.cfg import entrypoint
from ultralytics.models.deimv2.train import DEIMv2Trainer
from ultralytics.models.deimv2.val import DEIMv2Validator
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.models.rtdetr.val import RTDETRValidator
from ultralytics.models.utils.deimv2 import DEIMv2DetectionLoss
from ultralytics.nn.modules import DEIMv2Decoder
from ultralytics.nn.modules.deimv2 import DEIMv2Output
from ultralytics.nn.tasks import DEIMv2DetectionModel
from ultralytics.utils import YAML


def _tiny_deimv2():
    cfg = {
        "nc": 2,
        "backbone": [[-1, 1, "Conv", [16, 3, 2]], [-1, 1, "Conv", [32, 3, 2]]],
        "head": [[[0, 1], 1, "DEIMv2Decoder", ["nc", 32, 8, [2, 4], 4, 2, 64, 0.0, -1, 4]]],
    }
    return DEIMv2DetectionModel(cfg, verbose=False, summary=False)


@pytest.mark.parametrize(
    "build,wrapper,other,trainer,validator",
    [
        (_tiny_deimv2, DEIMv2, RTDETR, DEIMv2Trainer, DEIMv2Validator),
        (tiny_rtdetr, RTDETR, DEIMv2, RTDETRTrainer, RTDETRValidator),
    ],
)
def test_explicit_detr_wrappers(tmp_path, monkeypatch, build, wrapper, other, trainer, validator):
    """显式入口决定训练和验证流程，文件名、检测头和检查点都不能静默切换包装器。"""
    network = build()
    cfg = tmp_path / f"{other.cli_wrapper}-network.yaml"
    YAML.save(cfg, network.yaml)
    weight = tmp_path / "best.pt"
    wrapper(cfg).save(weight)
    for source in (cfg, weight):
        owner = wrapper(source)
        assert type(owner) is wrapper and type(owner.model) is type(network)
        assert owner._smart_load("trainer") is trainer
        assert owner._smart_load("validator") is validator
        assert trainer.model_class is type(network) and trainer.validator_class is validator
        with pytest.raises(ValueError, match="入口|需要"):
            other(source)
        with pytest.raises(ValueError, match="显式"):
            YOLO(source)

    calls = []
    monkeypatch.setattr(wrapper, "predict", lambda self, **kwargs: calls.append((type(self), kwargs)))
    entrypoint(f"yolo predict wrapper={wrapper.__name__} model={weight} source=image.jpg")
    assert len(calls) == 1 and calls[0][0] is wrapper and "wrapper" not in calls[0][1]
    with pytest.raises(ValueError, match="显式"):
        entrypoint(f"yolo predict model={weight} source=image.jpg")

    commands = []
    monkeypatch.setattr("ultralytics.engine.trainer.subprocess.run", lambda cmd, **kwargs: commands.append(cmd))
    monkeypatch.setattr("ultralytics.engine.model.checks.check_pip_update_available", lambda: None)
    wrapper(weight).train(data=["test.yaml"], project=str(tmp_path), plots=False)
    assert len(commands) == 1 and f"wrapper={wrapper.cli_wrapper}" in commands[0]


@pytest.mark.parametrize("empty", [False, True])
def test_deimv2_training_and_prediction(empty):
    """分布、去噪和空目标都能通过普通模型入口反向。"""
    torch.manual_seed(0)
    model = _tiny_deimv2()
    head = model.model[-1]
    assert isinstance(head, DEIMv2Decoder)
    batch = detection_batch(empty=empty)

    # 区分末层和浅层的分布，确保自蒸馏分支产生非零监督。
    with torch.no_grad():
        head.dec_bbox_head[-1].layers[-1].bias[0] = 0.5
    raw = model.predict(batch["img"], batch=model._prepare_targets(batch))
    assert raw.corners.shape[-1] == 4 * 33
    assert (raw.dn_meta is None) == empty
    loss, items = model.loss(batch, raw)
    assert isinstance(model.criterion, DEIMv2DetectionLoss)
    assert set(items) == {"mal_loss", "l1_loss", "giou_loss", "fgl_loss", "ddf_loss"}
    assert all(v.isfinite() and v >= 0 for v in items.values())
    assert items["ddf_loss"] > 0
    if empty:
        assert items["l1_loss"] == items["giou_loss"] == items["fgl_loss"] == 0
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())

    model.eval()
    with torch.no_grad():
        preds, output = model(batch["img"])
        assert preds.shape == (2, 8, 6)
        assert output.boxes.shape == (1, 2, 8, 4)
        assert model.loss(batch, (preds, output))[0].isfinite()
        head.export = True
        torch.testing.assert_close(model(batch["img"]), preds)


def test_deimv2_inverted_boxes_keep_l1_gradient_without_giou_reward():
    """反向框不会抢占正常框的匹配，L1 仍能纠正其宽高。"""
    head = _tiny_deimv2().model[-1]
    criterion = DEIMv2DetectionLoss()
    reference = torch.tensor([[[0.5, 0.5, 0.2, 0.2]]])
    logits = torch.zeros(1, 1, 4, head.box_bins.numel())
    logits[..., 0] = 40.0
    inverted = head._decode_boxes(logits.softmax(-1), reference).requires_grad_()
    assert (inverted[..., 2:] < 0).all()

    gt = torch.tensor([[0.5, 0.5, 0.03, 0.03]])
    classes = torch.zeros(1, dtype=torch.long)
    valid = gt.unsqueeze(0)
    scores = torch.zeros(1, 2, head.nc)
    candidates = torch.cat((inverted.detach(), valid), dim=1)
    matches = criterion.matcher(candidates, scores, gt, classes, [1])
    assert matches[0][0].tolist() == [1]

    scores = scores[:, :1]
    output = DEIMv2Output(
        boxes=inverted.unsqueeze(0),
        scores=scores.unsqueeze(0),
        corners=logits.flatten(-2).unsqueeze(0),
        reference=reference,
        coarse_boxes=valid,
        coarse_scores=scores,
        encoder_boxes=valid,
        encoder_scores=scores,
        dn_meta=None,
    )
    targets = {"bboxes": gt, "cls": classes, "gt_groups": [1]}
    losses = criterion(output, targets, head.box_bins)
    assert all(value.isfinite() and value >= 0 for value in losses.values())
    assert losses["giou_loss"] > 0
    losses["l1_loss"].backward()
    torch.testing.assert_close(inverted.grad[..., 2:], torch.full((1, 1, 2), -5.0))


def test_deimv2_validation_uses_full_loss_with_regular_predictions(tmp_path):
    """一次验证前向同时得到完整损失和隔离去噪后的评估输出。"""
    torch.manual_seed(0)
    model = _tiny_deimv2().eval()
    head = model.model[-1]
    head.eval_idx = 0  # 验证预测按指定评估层输出，DDF 仍以末层为教师。
    batch = detection_batch()
    batch["img"] = (batch["img"] * 255).byte()
    batch["im_file"] = tuple(str(tmp_path / f"{i}.jpg") for i in range(2))
    batch["ori_shape"] = [(32, 32)] * 2
    batch["ratio_pad"] = [((1, 1), (0, 0))] * 2
    with torch.no_grad():
        head.dec_bbox_head[-1].layers[-1].bias[0] = 0.5
        baseline, _ = model(batch["img"].float() / 255)

    class Images:
        im_files = batch["im_file"]

        def __len__(self):
            return len(self.im_files)

    class Batches(list):
        dataset = Images()

    loader = Batches([dict(batch)])
    validator = DEIMv2Validator(loader, save_dir=tmp_path, args={"imgsz": 32, "plots": False})
    trainer = SimpleNamespace(
        model=model,
        ema=SimpleNamespace(ema=model),
        world_size=1,
        device=torch.device("cpu"),
        data={"val": str(tmp_path)},
        args=SimpleNamespace(compile=False),
        amp=False,
        epoch=0,
        epochs=2,
        stopper=SimpleNamespace(possible_stop=False),
        loss_items={k: torch.zeros(()) for k in ("mal_loss", "l1_loss", "giou_loss", "fgl_loss", "ddf_loss")},
        label_loss_items=lambda losses, prefix: {f"{prefix}/{k}": v for k, v in losses.items()},
    )
    outputs = []
    rng = torch.random.get_rng_state()
    with head.register_forward_hook(lambda _module, _inputs, output: outputs.append(output)):
        stats = validator(trainer)
    assert len(outputs) == 1
    predictions, raw = outputs[0]
    assert raw.boxes.shape[0] == len(head.decoder)
    assert raw.dn_meta["dn_num_split"] == [8, 8]
    torch.testing.assert_close(predictions, baseline, atol=1e-6, rtol=1e-5)
    assert stats["val/ddf_loss"] > 0
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert not model.training


def _ddp_worker(rank, world_size, init_method):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=init_method, rank=rank, world_size=world_size, timeout=timedelta(seconds=30)
    )
    try:
        model = DistributedDataParallel(_tiny_deimv2(), find_unused_parameters=False)
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
        for empty in (rank == 0, True, False):
            optimizer.zero_grad(set_to_none=True)
            loss, _ = model(detection_batch(empty=empty))
            assert loss.isfinite()
            loss.backward()
            assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
            optimizer.step()

        model = model.module.eval()
        validator = object.__new__(DEIMv2Validator)
        validator.dataloader = [detection_batch()] * (2 - rank)
        validator.device = torch.device("cpu")
        validator._full_loss = validator._distributed_loss = True
        validator._loss_steps = 2
        with torch.inference_mode():
            for batch in validator.dataloader:
                preds = validator._forward_batch(model, batch)
                assert all(value.isfinite() for value in validator._batch_loss(model, batch, preds).values())
            assert validator._loss_batch_count() == 2
    finally:
        dist.destroy_process_group()


def test_deimv2_ddp_normalizes_losses_with_empty_rank(tmp_path):
    """各 rank 目标数不一致时仍同步归一化，并在后续批次继续训练。"""
    run_gloo_workers(_ddp_worker, tmp_path)
