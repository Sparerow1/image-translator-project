"""Unit tests: selectable backbones, the training step's settings and the benchmark (D10)."""

from __future__ import annotations

import itertools
import multiprocessing as mp
import os
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from torch import nn

from training.detection.__main__ import BACKBONE_NAMES, VARIANT_NAMES
from training.detection.model import network
from training.detection.model.losses import BatchTargets, image_targets
from training.detection.model.network import (
    BACKBONES,
    STRIDES,
    DetectorConfig,
    TextDetector,
)
from training.detection.model.onnx_export import check_onnx, export_onnx
from training.detection.train import benchmark
from training.detection.train.benchmark import (
    GpuMonitor,
    ModelSpeed,
    Setup,
    Together,
    format_row,
    plan,
)
from training.detection.train.data import AugmentConfig
from training.detection.train.loop import TrainConfig, Trainer


def _small(backbone: str) -> DetectorConfig:
    return DetectorConfig(pyramid_channels=16, head_convs=1, mask_channels=8, backbone=backbone)


def test_the_command_line_offers_every_backbone_and_variant():
    assert set(BACKBONES) == set(BACKBONE_NAMES)
    assert set(benchmark.VARIANTS) == set(VARIANT_NAMES)


@pytest.mark.parametrize("backbone", BACKBONE_NAMES)
def test_every_backbone_has_the_same_outputs_and_runs_in_cv2(backbone, tmp_path):
    model = TextDetector(_small(backbone)).eval()
    with torch.no_grad():
        out = model(torch.rand(1, 1, 64, 96))
    assert [tuple(s.shape) for s in out.scores] == [(1, 1, 64 // s, 96 // s) for s in STRIDES]
    assert tuple(out.mask.shape) == (1, 1, 64, 96)
    path = export_onnx(model, tmp_path / "net.onnx", height=128, width=96)
    assert check_onnx(model, path, sizes=((128, 96), (96, 160))) < 1e-3


def test_the_backbone_name_picks_the_network():
    plain, regnet = (TextDetector(_small(name)) for name in ("resnet34", "regnet_x_3_2gf"))
    assert plain.stem[0].kernel_size == (7, 7) and regnet.stem[0].kernel_size == (3, 3)
    with pytest.raises(ValueError, match="resnet34, regnet_x_3_2gf"):
        TextDetector(DetectorConfig(backbone="vgg"))


def test_settings_saved_before_backbones_existed_mean_resnet34():
    old = {"pyramid_channels": 128, "head_convs": 2, "mask_channels": 64}
    assert DetectorConfig(**old) == DetectorConfig(backbone="resnet34")


@pytest.mark.parametrize("backbone, builder, conv", [
    ("resnet34", "resnet34", lambda net: net.conv1),
    ("regnet_x_3_2gf", "regnet_x_3_2gf", lambda net: net.stem[0])])
def test_pretrained_uses_v1_weights_and_sums_their_colours(monkeypatch, backbone, builder, conv):
    real, seen = getattr(network, builder), {}

    def build(weights):   # no download: random weights, but note which were asked for
        seen["weights"], seen["net"] = weights, real(weights=None)
        return seen["net"]

    monkeypatch.setattr(network, builder, build)
    model = TextDetector(_small(backbone), pretrained=True)
    assert seen["weights"].name == "IMAGENET1K_V1"
    colour = conv(seen["net"]).weight
    assert colour.shape[1] == 3
    assert torch.equal(model.stem[0].weight, colour.sum(dim=1, keepdim=True))
    TextDetector(_small(backbone))
    assert seen["weights"] is None


def test_targets_are_pinned_whole_for_the_copy_to_the_gpu(monkeypatch):
    # The DataLoader pins only objects that have pin_memory(); the targets had none.
    from torch.utils.data._utils.pin_memory import pin_memory

    boxes = torch.tensor([[8.0, 8.0, 40.0, 60.0]])
    targets = BatchTargets.stack([image_targets(boxes, 64, 64, None,
                                                torch.tensor([[40.0, 0.0, 64.0, 64.0]]))])
    pinned = []
    monkeypatch.setattr(torch.Tensor, "pin_memory",
                        lambda self, *_: pinned.append(self) or self.clone())
    result = pin_memory(targets)
    assert len(pinned) == 4
    for name in ("labels", "boxes", "fallback", "ignore"):
        assert torch.equal(getattr(result, name), getattr(targets, name))


def _batch():
    generator = torch.Generator().manual_seed(1)
    boxes = [torch.tensor([[8.0, 8.0, 40.0, 60.0]]), torch.zeros(0, 4)]
    masks = torch.zeros(2, 64, 64, dtype=torch.uint8)
    masks[0, 10:50, 10:30] = 1
    return (torch.rand(2, 1, 64, 64, generator=generator), masks, boxes,
            BatchTargets.stack([image_targets(b, 64, 64) for b in boxes]))


def _trainer(**settings) -> Trainer:
    torch.manual_seed(0)
    return Trainer(TrainConfig("data", "run", pretrained=False, device="cpu",
                               model=_small("resnet34"), **settings))


def test_the_speed_settings_learn_the_same_thing(monkeypatch):
    real = torch.compile
    compiled = []
    # The eager backend runs the real capture without needing a C++ compiler.
    monkeypatch.setattr(torch, "compile", lambda model: compiled.append(model)
                        or real(model, backend="eager"))
    plain, fast = _trainer(), _trainer(compile=True, fused=True)
    assert compiled == [fast.model]
    assert fast.optimizer.defaults["fused"] is True and not plain.optimizer.defaults["fused"]
    before = [p.detach().clone() for p in plain.model.parameters()]
    for _ in range(2):
        a, b = plain.step(_batch(), 1e-3), fast.step(_batch(), 1e-3)
        assert float(a["total"]) == pytest.approx(float(b["total"]), rel=1e-4)
    assert any(not torch.equal(x, y) for x, y in
               zip(before, plain.model.parameters(), strict=True))
    slow, quick = plain.model.state_dict(), fast.model.state_dict()
    assert slow.keys() == quick.keys()   # checkpoints don't show the compiled wrapper
    assert all(torch.allclose(slow[key], quick[key], atol=1e-4) for key in slow)


def test_a_step_uses_the_learning_rate_it_is_given():
    trainer = _trainer()
    before = [p.detach().clone() for p in trainer.model.parameters()]
    trainer.step(_batch(), 0.0)
    assert all(torch.equal(x, y) for x, y in
               zip(before, trainer.model.parameters(), strict=True))


def test_plan_measures_each_model_alone_and_then_together():
    setups = plan(["a", "b"], [32, 128], ["fast"], together=True)
    assert setups == [Setup(("a",), 32, "fast"), Setup(("a",), 128, "fast"),
                      Setup(("b",), 32, "fast"), Setup(("b",), 128, "fast"),
                      Setup(("a", "b"), 32, "fast"), Setup(("a", "b"), 128, "fast")]
    assert len(plan(["a", "b"], [32], ["plain", "fast"], together=False)) == 4


def test_gpu_numbers_cover_only_the_timed_part_and_missing_ones_are_none():
    monitor = GpuMonitor()
    assert monitor.summary(0, 10) == {"power_w": None, "gpu_memory_gb": None}
    monitor._samples = [(4.0, "100.0, 9000\n"), (15.0, "600.0, 1000\n"),
                        (20.0, "700.0, 2000\n"), (21.0, "20.0, 9000\n")]
    assert monitor.summary(5, 20.5) == {"power_w": 650, "gpu_memory_gb": 2.1}   # no idle tail
    monitor._samples = [(1.0, "[N/A], 1000\n")]
    assert monitor.summary(0, 10) == {"power_w": None, "gpu_memory_gb": 1.0}


@pytest.mark.parametrize("visible, gpu", [(None, "0"), ("", "0"), ("2,3", "2")])
def test_the_monitor_watches_the_gpu_that_trains(monkeypatch, visible, gpu):
    commands = []

    def popen(command, **_options):
        commands.append(command)
        raise OSError

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    if visible is not None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    monkeypatch.setattr(benchmark.subprocess, "Popen", popen)
    with GpuMonitor():
        pass
    assert commands[0][:3] == ["nvidia-smi", "-i", gpu]

def test_monitor_works_without_nvidia_smi(monkeypatch):
    monkeypatch.setenv("PATH", "")
    with GpuMonitor() as monitor:
        pass
    assert monitor.summary(0, 5)["power_w"] is None


class SlowTrainer:
    """Stands in for the real one: every step takes ``step_s`` seconds."""

    step_s = 0.02

    def __init__(self, config):
        self.config = config
        self.seen = self.config.seen = []

    def step(self, batch, _lr):
        self.seen.append((time.monotonic(), batch))
        time.sleep(self.step_s)


@pytest.fixture
def fake_training(monkeypatch):
    monkeypatch.setattr(benchmark, "Trainer", SlowTrainer)
    monkeypatch.setattr(benchmark, "_batches", lambda _config, _fresh: itertools.count())


def _bench_config(batch_size=8, workers=0) -> TrainConfig:
    return TrainConfig("data", "", batch_size=batch_size, workers=workers, device="cpu")


def test_speed_counts_pages_not_steps(fake_training):
    config = _bench_config(batch_size=8)
    speed = benchmark._time_steps(config, 0.5, 2, False, Together(1), 0)
    timed = [t for t, _ in config.seen if speed.started <= t < speed.ended]
    assert len(timed) == len(config.seen) - 2   # not the warm-up
    assert speed.pages_per_s == pytest.approx(8 * len(timed) / (speed.ended - speed.started),
                                              abs=0.1)
    assert 0.5 <= speed.ended - speed.started < 2


def test_pages_read_ahead_are_thrown_away_before_timing(fake_training):
    fresh, kept = _bench_config(workers=3), _bench_config(workers=3)
    benchmark._time_steps(fresh, 0.05, 2, True, Together(1), 0)
    benchmark._time_steps(kept, 0.05, 2, False, Together(1), 0)
    assert [batch for _, batch in fresh.seen][:3] == [0, 1, 8]   # 2 per worker skipped
    assert [batch for _, batch in kept.seen][:3] == [0, 1, 2]


def test_models_side_by_side_are_timed_while_the_other_trains(fake_training):
    """One model warms up for much longer: the other trains on, before and after its timing."""
    together, configs = Together(2), [_bench_config(), _bench_config()]
    with ThreadPoolExecutor(2) as pool:
        quick, slow = (job.result() for job in [
            pool.submit(benchmark._time_steps, config, 0.4, warmup, False, together, index)
            for index, (config, warmup) in enumerate(zip(configs, (1, 25), strict=True))])
    warmed_up = configs[1].seen[24][0]
    assert quick.started > warmed_up and slow.started > warmed_up
    for config, other in ((configs[0], slow), (configs[1], quick)):
        assert config.seen[-1][0] >= other.ended - 0.2
    gaps = [b[0] - a[0] for a, b in itertools.pairwise(configs[0].seen)]
    assert max(gaps) < 0.35   # it never stood still for the 0.5 s warm-up of the other


def _die(_pipe, _together):
    os._exit(9)


def _train_until_told(pipe, together):
    end = time.monotonic() + 60
    while time.monotonic() < end and not together.failed:
        time.sleep(0.01)
    pipe.send(ModelSpeed("b", error="told to stop" if together.failed else "never told"))


def test_a_killed_process_stops_the_others():
    context = mp.get_context("spawn")
    together, pipes, processes = Together(2), [], []
    for target in (_die, _train_until_told):
        ours, theirs = context.Pipe(duplex=False)
        processes.append(context.Process(target=target, args=(theirs, together)))
        processes[-1].start()
        theirs.close()
        pipes.append(ours)
    first, second = benchmark._collect(Setup(("a", "b"), 2, "plain"), pipes, together)
    for process in processes:
        process.join()
    assert first.backbone == "a" and "killed" in first.error
    assert second.error == "told to stop"


@pytest.mark.parametrize("error, reported", [
    (torch.cuda.OutOfMemoryError("no room"), "out of GPU memory"),
    (ValueError("bad page"), "ValueError: bad page")])
def test_a_failing_model_is_reported_and_stops_the_others(monkeypatch, error, reported):
    def fail(*_args):
        raise error

    together = Together(2)

    def run(index):
        ours, theirs = mp.get_context("spawn").Pipe(duplex=False)
        benchmark._child(_bench_config(), 60, 1, False, together, index, theirs)
        return ours.recv()

    with monkeypatch.context() as patch:
        patch.setattr(benchmark, "_time_steps", fail)
        assert run(0) == ModelSpeed("resnet34", error=reported)
    monkeypatch.setattr(benchmark, "Trainer", SlowTrainer)
    monkeypatch.setattr(benchmark, "_batches", lambda *_args: itertools.count())
    assert "another model" in run(1).error


def test_each_variant_sets_its_speed_settings():
    base = _bench_config()
    settings = {name: benchmark.config_for(Setup(("regnet_x_3_2gf",), 64, name),
                                           "regnet_x_3_2gf", base) for name in VARIANT_NAMES}
    assert {name: (c.compile, c.fused) for name, c in settings.items()} == {
        "plain": (False, False), "fused": (False, True), "compile": (True, False),
        "fast": (True, True)}
    assert all((c.batch_size, c.model.backbone) == (64, "regnet_x_3_2gf")
               for c in settings.values())


def test_rows_show_the_sum_or_the_reason_for_failure():
    result = {"backbones": ("a", "b"), "batch_size": 32, "variant": "fast",
              "total_pages_per_s": 300.0, "power_w": 900,
              "models": [{"backbone": "a", "pages_per_s": 200.0, "memory_gb": 36.0, "error": None},
                         {"backbone": "b", "pages_per_s": 100.0, "memory_gb": 40.0,
                          "error": None}]}
    row = format_row(result)
    assert "300 pages/s (200 + 100)" in row and "76.0 GB" in row and "900 W" in row
    result["models"][1]["error"] = "out of GPU memory"
    assert "failed (b: out of GPU memory)" in format_row(result)


def test_crops_are_repeated_or_read_fresh(monkeypatch):
    class Loader(list):
        pass

    monkeypatch.setattr(benchmark, "training_records", lambda *_a, **_k: [1])
    monkeypatch.setattr(benchmark, "make_loader", lambda *_a: Loader(range(6)))
    config = TrainConfig("data", "", augment=AugmentConfig(crop=64))

    def first(count, from_loader):
        batches = benchmark._batches(config, from_loader)
        return [next(batches) for _ in range(count)]

    assert first(8, False) == [0, 1, 2, 3, 0, 1, 2, 3]
    assert first(8, True) == [0, 1, 2, 3, 4, 5, 0, 1]
    monkeypatch.setattr(benchmark, "make_loader", lambda *_a: Loader())
    with pytest.raises(ValueError, match="fewer than"):
        first(1, False)


def test_regnet_stem_has_no_pooling_before_its_first_stage():
    # RegNet's first stage halves the size itself; pooling too would shift every level.
    assert isinstance(TextDetector(_small("regnet_x_3_2gf")).pool, nn.Identity)
