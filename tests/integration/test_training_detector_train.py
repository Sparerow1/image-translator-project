"""Integration: train, resume, score and export the detector on fake Manga109 (D10).

Runs on CPU in seconds: a tiny run on the ``fake_manga109`` fixture, no
pretrained weights (no download), no real dataset.
"""

from __future__ import annotations

import json
import os
from dataclasses import replace

import cv2
import numpy as np
import pytest
import torch

from training.detection.__main__ import main as cli_main
from training.detection.dataset.export import export_manga109
from training.detection.dataset.splits import make_splits
from training.detection.synthetic.generate import SyntheticConfig, make_synthetic_set
from training.detection.testset.core import ReviewStatus, TestSet, build_test_set
from training.detection.train.loop import TrainConfig, load_model, train

pytestmark = pytest.mark.integration


@pytest.fixture
def data_dir(fake_manga109, tmp_path):
    out = tmp_path / "data"
    splits = make_splits([f"Book{i}" for i in range(5)], val_count=1, test_count=1)
    export_manga109(fake_manga109, out, splits=splits, workers=1)
    return out


def _config(data_dir, run, epochs):
    from training.detection.model.network import DetectorConfig
    from training.detection.train.data import AugmentConfig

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
    assert "erase_score" in first and first["round"] == 1
    lines = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert any("validation" in line for line in lines)
    assert all(np.isfinite(line["total"]) for line in lines if "total" in line)
    step_after_one = torch.load(run / "last.pt", weights_only=False)["step"]

    second = train(_config(data_dir, run, epochs=2))  # resumes at epoch 1
    state = torch.load(run / "last.pt", weights_only=False)
    assert state["epoch"] == 1 and state["step"] == 2 * step_after_one
    assert second["epoch"] == 1
    assert load_model(run / "best.pt").config.pyramid_channels == 16
    # Every round is kept (det-v4 lost rounds 1 and 3-5), each with its own weights.
    assert sorted(p.name for p in (run / "rounds").iterdir()) == ["round-01.pt", "round-02.pt"]
    one, two = (load_model(run / "rounds" / f"round-0{n}.pt").state_dict() for n in (1, 2))
    assert any(not torch.equal(one[key], two[key]) for key in one)
    assert all(torch.equal(two[key], value) for key, value in state["model"].items())


def test_best_follows_the_erase_score_not_the_last_round(data_dir, tmp_path, monkeypatch):
    from training.detection.train import loop

    scores = iter([97.0, 99.0, 98.0])
    monkeypatch.setattr(loop, "validate", lambda model, config: {
        "erase_score": next(scores), "score_v2": 0.5})
    train(_config(data_dir, tmp_path / "run", epochs=3))
    best = torch.load(tmp_path / "run" / "best.pt", weights_only=False)
    assert (best["epoch"], best["best"]) == (1, 99.0)


def test_a_first_round_with_a_negative_score_is_still_saved_as_best(data_dir, tmp_path,
                                                                    monkeypatch):
    from training.detection.train import loop

    monkeypatch.setattr(loop, "validate", lambda model, config: {"erase_score": -40.0})
    train(_config(data_dir, tmp_path / "run", epochs=1))
    assert (tmp_path / "run" / "best.pt").is_file()


def test_resuming_with_another_selection_score_is_refused(data_dir, tmp_path):
    run = tmp_path / "run"
    config = _config(data_dir, run, epochs=1)
    config.select_by = "score_v2"
    train(config)
    saved = (run / "config.json").read_text()
    with pytest.raises(ValueError, match="select_by"):
        train(_config(data_dir, run, epochs=2))
    assert (run / "config.json").read_text() == saved


def test_validation_uses_hard_pages_and_hints_and_the_cli_agrees(data_dir, tmp_path, capsys,
                                                                 make_font, monkeypatch):
    """A run validated on real + hard pages with hints; `validate` gives the same scores."""
    from training.detection.train import loop
    from training.detection.train.hints import PageHint, write_hints

    font = make_font(tmp_path / "fonts" / "T.ttf", "右左テキストです0123456789")
    make_synthetic_set(data_dir, data_dir, 2, [font], split="val", seed=1,
                       config=SyntheticConfig(min_contrast=0, placement_tries=200))
    records = (data_dir / "manga109" / "val" / "labels.jsonl").read_text().splitlines()
    hints_file = tmp_path / "val-hints.jsonl"
    write_hints(hints_file, [PageHint(json.loads(line)["id"], [[0, 0, 200, 25]])
                             for line in records])
    config = _config(data_dir, tmp_path / "run", epochs=1)
    config.val_pages, config.val_hints = None, str(hints_file)
    config.augment = replace(config.augment, long_side=1024)     # the CLI's page size
    seen, real = [], loop.validate_detector
    monkeypatch.setattr(loop, "validate_detector", lambda *args, **options:
                        seen.append(options["hints"]) or real(*args, **options))
    summary = train(config)
    assert [set(hints) for hints in seen] == [{json.loads(line)["id"] for line in records}]
    assert (summary["pages"], summary["hard_pages"]) == (len(records), 2)

    checkpoint = tmp_path / "run" / "rounds" / "round-01.pt"
    assert cli_main(["validate", "--checkpoints", str(checkpoint), "--data", str(data_dir),
                     "--hints", str(hints_file), "--workers", "2"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["best"] == str(checkpoint)
    scored = result["checkpoints"][str(checkpoint)]
    expected = {k: v for k, v in summary.items() if k not in ("epoch", "round", "step")}
    assert scored == pytest.approx(expected, abs=0.02)


def test_a_missing_validation_hints_file_stops_the_run_before_training(data_dir, tmp_path):
    config = _config(data_dir, tmp_path / "run", epochs=1)
    config.val_hints = str(tmp_path / "missing.jsonl")
    with pytest.raises(FileNotFoundError):
        train(config)
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("saved, match", [
    ({}, "select_by='score'"),                                   # det-v1: before select_by
    ({"select_by": "erase_score", "max_stray": 5.0}, "max_stray"),
    ({"select_by": "erase_score", "val_hints": "h.jsonl"}, "val_hints")])
def test_resume_check_compares_how_the_best_round_was_picked(tmp_path, saved, match):
    from training.detection.train.loop import _check_same_selection

    torch.save({"train_config": saved}, tmp_path / "last.pt")
    with pytest.raises(ValueError, match=match):
        _check_same_selection(tmp_path / "last.pt", TrainConfig("data", "run"))
    torch.save({"train_config": {"select_by": "erase_score"}}, tmp_path / "last.pt")
    _check_same_selection(tmp_path / "last.pt", TrainConfig("data", "run"))


def test_train_uses_synthetic_pages_when_present(data_dir, tmp_path, make_font):
    font = make_font(tmp_path / "fonts" / "T.ttf", "右左テキストです0123456789")
    make_synthetic_set(data_dir, data_dir, 3, [font], seed=1,
                       config=SyntheticConfig(min_contrast=0, placement_tries=200))
    config = _config(data_dir, tmp_path / "run", epochs=1)
    config.limit_train = None
    from training.detection.train.data import training_records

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


def test_finetune_for_missed_text_end_to_end(data_dir, fake_manga109, tmp_path, capsys,
                                             make_font):
    """det-v2 path: hints from a checkpoint (sound effects kept as background),
    synthetic pages that avoid unlabelled text, then a fine-tune from the
    checkpoint with every new option, choosing best.pt by score_v2."""
    from training.detection.train.hints import read_hints

    first = tmp_path / "v1"
    common = ["--data", str(data_dir), "--epochs", "1", "--batch-size", "2", "--crop", "128",
              "--workers", "0", "--limit-train", "4", "--val-pages", "2", "--log-every", "1",
              "--no-pretrained", "--device", "cpu", "--warmup-steps", "2"]
    assert cli_main(["train", "--run", str(first), *common]) == 0
    capsys.readouterr()
    coo = fake_manga109 / "annotations_COO"
    coo.mkdir()
    (coo / "Book0.xml").write_text(
        '<book title="Book0"><pages><page index="0" width="600" height="400">'
        '<onomatopoeia id="1" x0="10" y0="10" x1="60" y1="10" x2="60" y2="60" x3="10" y3="60">'
        'ドン</onomatopoeia></page></pages></book>', encoding="utf-8")

    hints_file = tmp_path / "hints.jsonl"
    assert cli_main(["hints", "--checkpoint", str(first / "best.pt"), "--data", str(data_dir),
                     "--hints", str(hints_file), "--manga109", str(fake_manga109),
                     "--score-threshold", "0.05"]) == 0
    summary = json.loads(capsys.readouterr().out)
    train_pages = sum(1 for _ in (data_dir / "manga109" / "train" / "labels.jsonl").open())
    assert summary["pages"] == train_pages == len(read_hints(hints_file))

    font = make_font(tmp_path / "fonts" / "T.ttf", "右左テキストです0123456789")
    assert cli_main(["synthetic", "--out", str(data_dir), "--count", "3", "--workers", "1",
                     "--font-dir", str(font.parent), "--hints", str(hints_file),
                     "--style-weight", "handwriting=3", "--big-text-prob", "0.2"]) == 0
    capsys.readouterr()
    assert cli_main(["synthetic", "--out", str(data_dir), "--count", "1", "--font-dir",
                     str(font.parent), "--style-weight", "handwriting"]) == 2

    second = tmp_path / "v2"
    assert cli_main(["train", "--run", str(second), *common,
                     "--init-from", str(first / "best.pt"), "--hints", str(hints_file),
                     "--hard-repeat", "3", "--mask-pos-weight", "2", "--tversky-beta", "0.7",
                     "--select-by", "score_v2"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert {"score_v2", "block_recall", "mask_f1_1px"} <= set(result)
    saved = json.loads((second / "config.json").read_text())
    assert saved["hints"] == str(hints_file) and saved["hard_repeat"] == 3
    assert saved["loss"]["mask_pos_weight"] == 2 and saved["select_by"] == "score_v2"
    assert torch.load(second / "best.pt", weights_only=False)["best"] == pytest.approx(
        result["score_v2"])


def test_init_from_loads_weights_and_refuses_another_network(data_dir, tmp_path):
    from training.detection.model.network import DetectorConfig, TextDetector
    from training.detection.train.loop import init_weights

    first = tmp_path / "v1"
    train(_config(data_dir, first, epochs=1))
    source = load_model(first / "best.pt")
    fresh = TextDetector(source.config)
    init_weights(fresh, first / "best.pt", "cpu")
    for a, b in zip(fresh.state_dict().values(), source.state_dict().values(), strict=True):
        assert torch.equal(a, b)
    with pytest.raises(ValueError, match="network settings"):
        init_weights(TextDetector(DetectorConfig(pyramid_channels=8, head_convs=1,
                                                 mask_channels=8)), first / "best.pt", "cpu")


def test_finetune_run_with_hints_picks_best_by_score_v2(data_dir, tmp_path):
    from training.detection.model.losses import LossConfig
    from training.detection.train.hints import PageHint, write_hints

    first = tmp_path / "v1"
    train(_config(data_dir, first, epochs=1))
    records = (data_dir / "manga109" / "train" / "labels.jsonl").read_text().splitlines()
    ids = [json.loads(line)["id"] for line in records]
    hints_file = tmp_path / "hints.jsonl"
    write_hints(hints_file, [PageHint(ids[0], [[0, 0, 40, 40]], 0.1, True)]
                + [PageHint(i) for i in ids[1:]])
    config = _config(data_dir, tmp_path / "v2", epochs=1)
    config.init_from = str(first / "best.pt")
    config.hints = str(hints_file)
    config.hard_repeat = 3
    config.select_by = "score_v2"
    config.loss = LossConfig(mask_pos_weight=2.0, tversky_beta=0.7)
    summary = train(config)
    assert {"score_v2", "block_recall", "mask_f1_1px"} <= set(summary)
    state = torch.load(tmp_path / "v2" / "best.pt", weights_only=False)
    assert state["best"] == pytest.approx(summary["score_v2"])
    saved = json.loads((tmp_path / "v2" / "config.json").read_text())
    assert saved["init_from"] == str(first / "best.pt") and saved["loss"]["tversky_beta"] == 0.7

    config.select_by = "nonsense"
    with pytest.raises(ValueError, match="select_by"):
        train(config)


def test_resuming_a_run_ignores_init_from(data_dir, tmp_path):
    first = tmp_path / "v1"
    train(_config(data_dir, first, epochs=1))
    other = tmp_path / "other"
    train(_config(data_dir, other, epochs=1))
    config = _config(data_dir, first, epochs=2)
    config.init_from = str(other / "best.pt")
    before = torch.load(first / "last.pt", weights_only=False)
    train(config)                                    # resumes epoch 1 from v1/last.pt
    after = torch.load(first / "last.pt", weights_only=False)
    assert after["epoch"] == 1 and after["step"] == 2 * before["step"]
    # Had init_from been applied, training would have restarted at epoch 0.
    lines = (first / "metrics.jsonl").read_text().splitlines()
    epochs = [json.loads(line)["validation"]["epoch"] for line in lines if "validation" in line]
    assert epochs == [0, 1]


def test_det_v3_tools_end_to_end(data_dir, tmp_path, capsys, make_font):
    """det-v3 path: hints with several workers (same file), synthetic pages with
    shouts, titles and the new letter styles, and the erase check (same
    numbers with several workers). The fine-tune itself is the det-v2 path
    (test above)."""
    first = tmp_path / "v2"
    common = ["--data", str(data_dir), "--epochs", "1", "--batch-size", "2", "--crop", "128",
              "--workers", "0", "--limit-train", "4", "--val-pages", "2", "--log-every", "1",
              "--no-pretrained", "--device", "cpu", "--warmup-steps", "2"]
    assert cli_main(["train", "--run", str(first), *common]) == 0
    checkpoint = str(first / "best.pt")
    one, two = tmp_path / "h1.jsonl", tmp_path / "h2.jsonl"
    # Ink recall is at most 1, so a cut-off above 1 makes every inked page
    # hard whatever the tiny model learned: 1 vs 2 workers then compares
    # real content. (Which boxes it finds, and so its ignore regions,
    # depends on the CPU thread count, so they are not asserted.)
    for path, workers in ((one, "1"), (two, "2")):
        assert cli_main(["hints", "--checkpoint", checkpoint, "--data", str(data_dir),
                         "--hints", str(path), "--score-threshold", "0.0",
                         "--hard-recall", "1.01", "--workers", workers]) == 0
    assert one.read_text() == two.read_text()
    hints = [json.loads(line) for line in one.read_text().splitlines()]
    assert hints and any(h["hard"] for h in hints)
    capsys.readouterr()

    font = make_font(tmp_path / "fonts" / "T.ttf", "右左テキストです0123456789!?ーっ")
    assert cli_main(["synthetic", "--out", str(data_dir), "--count", "4", "--workers", "1",
                     "--font-dir", str(font.parent), "--hints", str(one),
                     "--shout-prob", "0.3", "--title-prob", "0.3",
                     "--fill-weight", "screentone=0.2", "--fill-weight", "crosshatch=0.2",
                     "--fill-weight", "panel=0.2"]) == 0
    assert capsys.readouterr().out.startswith("4 pages")
    labels = (data_dir / "synthetic" / "train" / "labels.jsonl").read_text().splitlines()
    assert len(labels) == 4
    assert cli_main(["synthetic", "--out", str(data_dir), "--count", "1", "--font-dir",
                     str(font.parent), "--fill-weight", "neon=1"]) == 2

    results = []
    for workers in ("1", "2"):
        assert cli_main(["erase-check", "--checkpoint", checkpoint, "--data",
                         str(data_dir), "--split", "val", "--box-threshold", "0.0",
                         "--workers", workers, "--partial-ratio", "0", "0.5"]) == 0
        results.append(json.loads(capsys.readouterr().out))
    assert results[0] == results[1]
    result = results[0]
    val_pages = sum(1 for _ in (data_dir / "manga109" / "val" / "labels.jsonl").open())
    assert result["pages"] == val_pages and result["box_threshold"] == 0.0
    # The partial-mask rule is scored in the workers too, from the same predictions.
    off, rule = result["variants"]
    assert (off["rule"], rule["rule"]) == ("off", "ratio0.5-dark170")
    assert off["ink_left_pct"] == result["ink_left_pct"]
    assert rule["boxes"] == off["boxes"] and rule["pages"] == val_pages
    # Non-trivial numbers, so the 1 vs 2 workers comparison means something.
    assert result["boxes"] > 0 and result["stray_px_per_page"] > 0
    assert result["ink_left_pct"] > 0
    assert 0 <= result["ink_left_pct"] <= 100
    assert result["ink_left_pct"] == pytest.approx(
        result["left_outside_box_pct"] + result["left_inside_box_pct"], abs=0.002)


def test_regnet_run_trains_resumes_and_exports_from_the_command_line(data_dir, tmp_path, capsys):
    run = tmp_path / "regnet"

    def command(epochs, backbone):
        return ["train", "--run", str(run), "--data", str(data_dir), "--epochs", epochs,
                "--batch-size", "2", "--crop", "128", "--workers", "0", "--limit-train", "4",
                "--val-pages", "1", "--log-every", "1", "--no-pretrained", "--device", "cpu",
                "--backbone", backbone, "--fused"]

    assert cli_main(command("1", "regnet_x_3_2gf")) == 0
    saved = (run / "config.json").read_text()
    assert json.loads(saved)["model"]["backbone"] == "regnet_x_3_2gf"
    assert json.loads(saved)["fused"] is True and json.loads(saved)["compile"] is False
    with pytest.raises(ValueError, match="another run folder"):
        cli_main(command("2", "resnet34"))
    assert (run / "config.json").read_text() == saved
    assert cli_main(command("2", "regnet_x_3_2gf")) == 0
    assert torch.load(run / "last.pt", weights_only=False)["epoch"] == 1
    capsys.readouterr()
    assert cli_main(["export-onnx", "--checkpoint", str(run / "best.pt"),
                     "--onnx", str(tmp_path / "regnet.onnx")]) == 0
    assert "cv2.dnn matches" in capsys.readouterr().out


@pytest.mark.parametrize("log_every, saved_at", [(1, 1), (1000, 3)])
def test_a_broken_loss_stops_the_run_before_the_round_is_saved(data_dir, tmp_path, monkeypatch,
                                                               log_every, saved_at):
    from training.detection.train import loop

    real, calls = loop.detector_loss, []

    def broken_once(*args):
        losses = real(*args)
        calls.append(1)
        if len(calls) == 1:   # later losses may look fine again: it must still stop
            losses["total"] = losses["total"] * float("nan")
        return losses

    monkeypatch.setattr(loop, "detector_loss", broken_once)
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda self: None)
    config = _config(data_dir, tmp_path / "run", epochs=1)
    config.log_every = log_every
    with pytest.raises(FloatingPointError, match=f"step {saved_at}"):
        train(config)
    assert len(calls) == saved_at
    assert not (tmp_path / "run" / "rounds").exists() and not (tmp_path / "run/last.pt").exists()


def test_a_nan_gradient_stops_the_run_even_with_a_fine_loss(data_dir, tmp_path, monkeypatch):
    real = torch.nn.utils.clip_grad_norm_
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_",
                        lambda *args: real(*args) * float("nan"))
    with pytest.raises(FloatingPointError):
        train(_config(data_dir, tmp_path / "run", epochs=1))
    assert not (tmp_path / "run" / "rounds").exists()


def test_a_resumed_run_uses_its_own_fused_setting(data_dir, tmp_path):
    for epochs, fused in ((1, False), (2, True), (3, False)):
        config = _config(data_dir, tmp_path / "run", epochs=epochs)
        config.fused = fused
        train(config)
        saved = torch.load(tmp_path / "run" / "last.pt", weights_only=False)
        assert saved["epoch"] == epochs - 1
        assert bool(saved["optimizer"]["param_groups"][0]["fused"]) is fused


def test_benchmark_times_models_alone_and_side_by_side(data_dir, tmp_path, capsys):
    results = tmp_path / "out" / "speed.jsonl"
    assert cli_main(["benchmark", "--data", str(data_dir), "--batch-sizes", "2", "--variants",
                     "fused", "--together", "--crop", "64", "--workers", "0", "--seconds", "0.5",
                     "--warmup", "1", "--device", "cpu", "--results", str(results)]) == 0
    rows = [json.loads(line) for line in results.read_text().splitlines()]
    assert [row["backbones"] for row in rows] == [
        ["resnet34"], ["regnet_x_3_2gf"], ["resnet34", "regnet_x_3_2gf"]]
    for row in rows:
        assert row["variant"] == "fused"
        started = max(model["started"] for model in row["models"])
        assert min(model["ended"] for model in row["models"]) > started   # at the same time
        speeds = [model["pages_per_s"] for model in row["models"]]
        assert [model["backbone"] for model in row["models"]] == row["backbones"]
        assert all(speed > 0 for speed in speeds)
        assert row["total_pages_per_s"] == pytest.approx(sum(speeds), abs=0.11)
    assert capsys.readouterr().out.count("pages/s") == 3


def test_benchmark_reports_a_setup_that_fails_and_carries_on(data_dir, tmp_path, capsys):
    assert cli_main(["benchmark", "--data", str(data_dir), "--backbones", "resnet34",
                     "--batch-sizes", "5000", "2", "--variants", "plain", "--crop", "64",
                     "--workers", "0", "--seconds", "0.2", "--warmup", "1",
                     "--device", "cpu"]) == 0
    first, second = capsys.readouterr().out.splitlines()
    assert "failed" in first and "fewer than one batch of 5000" in first
    assert "pages/s" in second
