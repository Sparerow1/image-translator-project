"""Integration: train, resume, score and export the detector on fake Manga109 (D10).

Runs on CPU in seconds: a tiny run on the ``fake_manga109`` fixture, no
pretrained weights (no download), no real dataset.
"""

from __future__ import annotations

import json
import os

import cv2
import numpy as np
import pytest
import torch

from training.detection.__main__ import main as cli_main
from training.detection.export import export_manga109
from training.detection.splits import make_splits
from training.detection.synthetic import SyntheticConfig, make_synthetic_set
from training.detection.testset import ReviewStatus, TestSet, build_test_set
from training.detection.train import TrainConfig, load_model, train

pytestmark = pytest.mark.integration


@pytest.fixture
def data_dir(fake_manga109, tmp_path):
    out = tmp_path / "data"
    splits = make_splits([f"Book{i}" for i in range(5)], val_count=1, test_count=1)
    export_manga109(fake_manga109, out, splits=splits, workers=1)
    return out


def _config(data_dir, run, epochs):
    from training.detection.data import AugmentConfig
    from training.detection.model import DetectorConfig

    return TrainConfig(data_dir=str(data_dir), run_dir=str(run), epochs=epochs, batch_size=2,
                       workers=0, pretrained=False, limit_train=6, val_pages=2, log_every=1,
                       warmup_steps=2, device="cpu",
                       augment=AugmentConfig(crop=128, long_side=256),
                       model=DetectorConfig(pyramid_channels=16, head_convs=1,
                                            mask_channels=8))


def test_train_writes_checkpoints_and_resumes(data_dir, tmp_path):
    run = tmp_path / "run"
    first = train(_config(data_dir, run, epochs=1))
    assert {"box_f1", "mask_f1", "score"} <= set(first)
    assert (run / "last.pt").is_file() and (run / "best.pt").is_file()
    lines = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert any("validation" in line for line in lines)
    assert all(np.isfinite(line["total"]) for line in lines if "total" in line)
    step_after_one = torch.load(run / "last.pt", weights_only=False)["step"]

    second = train(_config(data_dir, run, epochs=2))  # resumes at epoch 1
    state = torch.load(run / "last.pt", weights_only=False)
    assert state["epoch"] == 1 and state["step"] == 2 * step_after_one
    assert second["epoch"] == 1
    assert load_model(run / "best.pt").config.pyramid_channels == 16


def test_train_uses_synthetic_pages_when_present(data_dir, tmp_path, make_font):
    font = make_font(tmp_path / "fonts" / "T.ttf", "右左テキストです0123456789")
    make_synthetic_set(data_dir, data_dir, 3, [font], seed=1,
                       config=SyntheticConfig(min_contrast=0, placement_tries=200))
    config = _config(data_dir, tmp_path / "run", epochs=1)
    config.limit_train = None
    from training.detection.data import training_records

    items = training_records(data_dir)
    assert sum(1 for _, r in items if r.source == "synthetic") == 3
    assert train(config)["pages"] == 2


def test_synthetic_pages_are_the_same_with_several_workers(data_dir, tmp_path, make_font):
    font = make_font(tmp_path / "fonts" / "T.ttf", "右左テキストです0123456789")
    config = SyntheticConfig(min_contrast=0, placement_tries=200)
    make_synthetic_set(data_dir, tmp_path / "one", 4, [font], seed=3, config=config)
    before = os.environ.get("OPENBLAS_NUM_THREADS")
    make_synthetic_set(data_dir, tmp_path / "two", 4, [font], seed=3, config=config, workers=2)
    assert os.environ.get("OPENBLAS_NUM_THREADS") == before  # restored afterwards
    one = tmp_path / "one" / "synthetic" / "train"
    two = tmp_path / "two" / "synthetic" / "train"
    assert (one / "labels.jsonl").read_text() == (two / "labels.jsonl").read_text()
    for name in ("masks/syn_000000.png", "masks/syn_000003.png"):
        assert np.array_equal(cv2.imread(str(one / name)), cv2.imread(str(two / name)))


def test_cli_train_evaluate_and_export_onnx(data_dir, tmp_path, capsys):
    run = tmp_path / "cli-run"
    assert cli_main(["train", "--run", str(run), "--data", str(data_dir), "--epochs", "1",
                     "--batch-size", "2", "--crop", "128", "--workers", "0",
                     "--limit-train", "4", "--val-pages", "1", "--log-every", "1",
                     "--no-pretrained", "--device", "cpu"]) == 0
    capsys.readouterr()
    assert cli_main(["evaluate", "--checkpoint", str(run / "best.pt"), "--data",
                     str(data_dir), "--split", "val", "--limit", "2"]) == 0
    assert json.loads(capsys.readouterr().out)["pages"] == 2

    build_test_set(data_dir, count=2)
    test_set = TestSet.load(data_dir / "testset")
    first = test_set.records[0].id
    test_set.reviews[first].status = ReviewStatus.APPROVED
    test_set.save()
    assert cli_main(["evaluate", "--checkpoint", str(run / "best.pt"), "--data",
                     str(data_dir), "--split", "testset"]) == 0
    assert json.loads(capsys.readouterr().out)["pages"] == 1  # approved pages only

    onnx_path = tmp_path / "detector.onnx"
    assert cli_main(["export-onnx", "--checkpoint", str(run / "best.pt"),
                     "--onnx", str(onnx_path)]) == 0
    assert onnx_path.is_file() and "cv2.dnn matches" in capsys.readouterr().out
