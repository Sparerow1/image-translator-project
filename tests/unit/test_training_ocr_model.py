"""Unit tests: our OCR network, its data and its training (D13)."""

from __future__ import annotations

import json
import random
from dataclasses import replace

import numpy as np
import pytest
import torch

from training.detection.dataset.export import PageRecord
from training.ocr.dataset.crops import MARGIN, write_crops
from training.ocr.dataset.packs import PackSet, PackWriter, read_pack
from training.ocr.model import onnx_export
from training.ocr.model.network import OcrConfig, OcrNetwork, grid_positions
from training.ocr.model.reading import (
    BLOCK_COST,
    as_input,
    balanced_batches,
    prepare,
    prepared_size,
    read_blocks,
    similar_batches,
    stack,
)
from training.ocr.model.vocab import END, PAD, START, UNKNOWN, Vocab
from training.ocr.train import benchmark, loop
from training.ocr.train.data import (
    AugmentConfig,
    BlockBatches,
    BlockDataset,
    augment,
    collate,
    cut,
)
from training.ocr.train.score import letters, score_readings

TINY = {"width": 32, "heads": 2, "encoder_layers": 1, "decoder_layers": 1, "max_length": 12}


def _tiny(vocab: int) -> OcrNetwork:
    torch.manual_seed(0)
    return OcrNetwork(OcrConfig(vocab=vocab, dropout=0.0, **TINY)).eval()


# --- vocabulary and scores --------------------------------------------------------------

def test_vocab_round_trip_and_unknown_characters():
    vocab = Vocab("あいう")
    assert len(vocab) == 7
    assert vocab.decode([*vocab.encode("うあ"), END, *vocab.encode("い")]) == "うあ"
    assert vocab.encode("龍") == [UNKNOWN]
    assert vocab.decode([PAD, START, UNKNOWN]) == "\ufffd"
    assert vocab.covers("あい") and not vocab.covers("あ龍")


def test_scores_count_letters_only_and_cap_each_block():
    scores = score_readings(["あいう…!", "xxxxxxxxx", "あ", ""], ["あいう!?", "かき", "あい", "…"])
    # Block 1 is right (marks don't count), block 2 counts 2 of 2 wrong, block 3 1 of 2.
    assert scores == {"cer": 3 / 7, "exact": 1 / 3, "mostly_wrong": 1 / 3, "blocks": 3,
                      "characters": 7}
    assert letters("ア、ー!12") == "アー12"
    with pytest.raises(ValueError):
        score_readings(["…"], ["…"])


# --- network ----------------------------------------------------------------------------

def test_writing_step_by_step_gives_the_same_scores_as_training():
    model = _tiny(20)
    pictures, sizes = torch.randn(2, 1, 48, 32), torch.tensor([[48, 32], [32, 16]])
    tokens = torch.randint(4, 20, (2, 6))
    with torch.no_grad():
        whole = model(pictures, sizes, tokens)
        picture, mask = model.encode(pictures, sizes)
        state = model.start_writing(picture)
        steps = torch.stack([model.write_next(tokens[:, i], i, state, mask) for i in range(6)], 1)
    assert torch.allclose(whole, steps, atol=1e-4)


def test_scores_of_wanted_places_only_are_the_same():
    model = _tiny(20)
    pictures, sizes = torch.randn(2, 1, 32, 32), torch.tensor([[32, 32], [32, 16]])
    tokens = torch.randint(4, 20, (2, 6))
    with torch.no_grad():
        whole = model(pictures, sizes, tokens)
        some = model(pictures, sizes, tokens, torch.tensor([0, 5, 7]))
    assert torch.allclose(some, torch.stack([whole[0, 0], whole[0, 5], whole[1, 1]]), atol=1e-6)


def test_a_character_never_sees_the_ones_after_it():
    model = _tiny(20)
    pictures, sizes = torch.randn(1, 1, 32, 32), torch.tensor([[32, 32]])
    tokens = torch.randint(4, 20, (1, 6))
    changed = tokens.clone()
    changed[0, 4:] = 5
    with torch.no_grad():
        a, b = model(pictures, sizes, tokens), model(pictures, sizes, changed)
    assert torch.allclose(a[0, :4], b[0, :4], atol=1e-5)
    assert not torch.allclose(a[0, 4], b[0, 4])


def test_padding_is_hidden_from_the_text_writer():
    model = _tiny(20)
    _, mask = model.encode(torch.randn(2, 1, 64, 48), torch.tensor([[64, 48], [20, 30]]))
    cells = mask[:, 0, 0].reshape(2, 4, 3)
    assert cells[0].all()
    assert cells[1].sum() == 2 * 2 and cells[1, :2, :2].all()


@pytest.mark.parametrize("training", [False, True])
def test_padding_never_changes_the_features_of_a_block(training):
    model = _tiny(20)
    # A new network's norms let zero through as zero; trained ones don't. Without this, the
    # zeroing after pooling would never be needed here.
    generator = torch.Generator().manual_seed(0)
    for norm in model.backbone.modules():
        if isinstance(norm, torch.nn.BatchNorm2d):
            norm.running_mean.normal_(0, 0.5, generator=generator)
            norm.running_var.uniform_(0.5, 2, generator=generator)
            torch.nn.init.normal_(norm.bias, 0, 0.5, generator=generator)
    small = np.random.default_rng(0).integers(0, 255, (40, 52), np.uint8)
    large = np.random.default_rng(1).integers(0, 255, (200, 170), np.uint8)
    if training:  # Norms use the whole batch then, so only the zeros outside can be checked.
        pictures, sizes = stack([small, large])
        cells = -(-sizes // 16)
        features = model.train()._features(as_input(pictures, cells.device), cells)
        assert features[0, :, 3:].eq(0).all() and features[0, :, :, 4:].eq(0).all()
        features.sum().backward()       # Zeroing in place must not break the gradient.
        assert model.backbone[0].weight.grad.abs().sum() > 0
        return
    with torch.no_grad():
        (one, one_size), (both, both_sizes) = stack([small]), stack([small, large])
        alone, _ = model.encode(as_input(one, one.device), one_size)
        padded, mask = model.encode(as_input(both, both.device), both_sizes)
    assert torch.allclose(padded[0][mask[0, 0, 0]], alone[0], atol=1e-4)


def test_unpadded_features_are_those_of_the_plain_resnet():
    model = _tiny(20)
    pictures = torch.randn(1, 1, 64, 48)
    with torch.no_grad():
        ours = model._features(pictures, torch.tensor([[4, 3]]))
        assert torch.allclose(ours, model.backbone(pictures), atol=1e-5)


def test_columns_count_from_the_right_edge_of_each_block():
    narrow, wide = grid_positions(2, 5, 16, torch.tensor([3, 5])).reshape(2, 2, 5, 16)
    assert torch.equal(narrow[:, :3], wide[:, 2:])
    assert not torch.equal(narrow[:, 0], wide[:, 0])


def test_grid_positions_tell_rows_and_columns_apart():
    grid = grid_positions(3, 4, 16, torch.tensor([4])).reshape(3, 4, 16)
    assert torch.equal(grid[0, 1, :8], grid[2, 1, :8]) is False
    assert torch.equal(grid[0, 1, 8:], grid[2, 1, 8:])        # Same column.
    assert torch.equal(grid[1, 0, :8], grid[1, 3, :8])        # Same row.


def test_the_first_filter_sums_the_colour_ones(monkeypatch):
    import torchvision

    colour = torchvision.models.resnet34(weights=None)
    monkeypatch.setattr(torchvision.models, "resnet34", lambda weights: colour)
    model = OcrNetwork(OcrConfig(vocab=10, **TINY))
    assert torch.allclose(model.backbone[0].weight, colour.conv1.weight.sum(1, keepdim=True))


# --- preparing and reading --------------------------------------------------------------

@pytest.mark.parametrize(("size", "expected"), [
    ((20, 60), (40, 120)),          # Small page text is enlarged twice.
    ((400, 1200), (222, 665)),      # Large blocks shrink to the area limit.
    ((10, 2000), (32, 768)),        # A very long one stops at the longest side.
])
def test_prepared_size_keeps_the_shape_within_limits(size, expected):
    assert prepared_size(*size) == expected


def test_stack_pads_with_white_to_multiples_of_sixteen():
    pictures, sizes = stack([np.full((40, 20), 255, np.uint8), np.zeros((17, 33), np.uint8)])
    assert pictures.shape == (2, 1, 48, 48)
    assert sizes.tolist() == [[40, 20], [17, 33]]
    assert pictures.dtype == torch.uint8
    seen = as_input(pictures, torch.device("cpu"))
    assert seen[0].eq(0).all()                        # White, like the padding.
    assert seen[1, 0, :17, :33].eq(-2).all() and seen[1, 0, 17:].eq(0).all()


@pytest.mark.parametrize("count", [1, 7, 40, 640])
def test_balanced_batches_are_about_equally_heavy(count):
    rng = np.random.default_rng(0)
    sizes = np.exp(rng.normal(4.8, 0.6, (640, 2))).clip(32, 700).astype(int)
    batches = balanced_batches(sizes, count)
    assert len(batches) == count and all(len(b) for b in batches)
    assert sorted(np.concatenate(batches)) == list(range(640))

    def cost(groups):
        return [(sizes[b].max(0).prod() + BLOCK_COST) * len(b) for b in groups]

    if count == 40:
        even = similar_batches(sizes, 16)
        assert max(cost(batches)) < 0.6 * max(cost(even))
        assert max(len(b) for b in batches) > 4 * min(len(b) for b in batches)
        # With the longest side of each batch only a little above most of its blocks.
        assert sum(cost(batches)) < 1.6 * sum(cost([[i] for i in range(640)]))


def test_balanced_batches_refuse_more_batches_than_pictures():
    with pytest.raises(ValueError):
        balanced_batches(np.full((3, 2), 32), 4)
    assert [len(b) for b in balanced_batches(np.full((3, 2), 32), 3)] == [1, 1, 1]


def test_similar_batches_hold_every_picture_once_with_little_padding():
    sizes = np.random.default_rng(0).integers(32, 400, (640, 2))
    batches = similar_batches(sizes, 32)
    assert sorted(np.concatenate(batches)) == list(range(640))
    assert [len(b) for b in batches] == [32] * 20
    padded = sum(sizes[b].max(0).prod() * len(b) for b in batches)
    by_height = np.argsort(sizes[:, 0]).reshape(-1, 32)
    assert padded < 0.8 * sum(sizes[b].max(0).prod() * 32 for b in by_height)
    assert [len(b) for b in similar_batches(sizes[:70], 32)] == [32, 32, 6]


def test_read_blocks_keeps_the_input_order():
    model, vocab = _tiny(7), Vocab("あいう")
    images = [np.random.default_rng(i).integers(0, 255, (30 + 20 * i, 25), np.uint8)
              for i in range(5)]
    together = read_blocks(model, vocab, images, batch=8)
    alone = [read_blocks(model, vocab, [image])[0] for image in images]
    assert [r.text for r in together] == [r.text for r in alone]
    assert [r.confidence for r in together] == pytest.approx([r.confidence for r in alone],
                                                             abs=1e-4)
    assert all(0 < r.confidence <= 1 and len(r.text) < 12 for r in together)
    assert not model.training


# --- packs and crops --------------------------------------------------------------------

def _pack(folder, blocks, number=0):
    with PackWriter(folder, number) as pack:
        for image, entry in blocks:
            pack.add(image, entry)


def test_pack_set_reads_what_was_written(tmp_path):
    images = [np.random.default_rng(i).integers(0, 255, (10 + i, 20 + 2 * i), np.uint8)
              for i in range(6)]
    _pack(tmp_path / "a", [(im, {"text": f"t{i}"}) for i, im in enumerate(images[:4])])
    _pack(tmp_path / "b", [(im, {"text": "x", "box": [1, 2, 9, 7]}) for im in images[4:]], 3)
    packs = PackSet([tmp_path / "a", tmp_path / "b"])
    assert len(packs) == 6
    assert all(np.array_equal(packs.image(i), images[i]) for i in range(6))
    assert packs.sizes.tolist()[:2] == [[20, 10], [22, 11]]
    assert packs.sizes.tolist()[4] == [8, 5]           # The box, not the margin.
    assert packs.boxes[:5] == [None] * 4 + [(1, 2, 9, 7)]
    assert [e["text"] for _, e in read_pack(tmp_path / "b", 3)] == ["x", "x"]


def test_a_failed_pack_leaves_no_listing(tmp_path):
    with pytest.raises(RuntimeError), PackWriter(tmp_path, 0) as pack:
        pack.add(np.zeros((4, 4), np.uint8), {"text": "a"})
        raise RuntimeError
    assert not list(tmp_path.glob("*.jsonl"))
    assert len(PackSet([tmp_path])) == 0


def test_crops_keep_a_margin_and_only_kept_blocks(tmp_path):
    import cv2

    page = np.random.default_rng(0).integers(0, 255, (200, 150), np.uint8)
    cv2.imwrite(str(tmp_path / "p.png"), page)
    record = PageRecord("p", "p.png", "", "t", 150, 200, book="B")
    blocks = [{"page": "p", "index": 0, "book": "B", "box": [5, 100, 40, 190],
               "text": "あ", "verdict": "keep", "read": "あ"},
              {"page": "p", "index": 1, "book": "B", "box": [50, 50, 60, 60],
               "text": "い", "verdict": "drop"}]
    assert write_crops(tmp_path, [record], blocks, tmp_path / "out") == {"B": 1}
    (image, entry), = read_pack(tmp_path / "out", 0)
    x0, y0, x1, y1 = entry["box"]
    assert (x0, y0) == (5, MARGIN) and image.shape == (200 - 100 + MARGIN, 40 + MARGIN)
    assert np.array_equal(image[y0:y1, x0:x1], page[100:190, 5:40])
    assert entry["mangaocr"] == "あ" and entry["page"] == "p"
    with pytest.raises(FileExistsError):
        write_crops(tmp_path, [record], blocks, tmp_path / "out")


# --- training data ----------------------------------------------------------------------

def test_cut_never_cuts_into_the_box_by_more_than_a_pixel():
    image = np.arange(60 * 50, dtype=np.int32).reshape(60, 50)
    box = (16, 16, 34, 44)
    for seed in range(200):
        crop = cut(image, box, random.Random(seed), jitter=5)
        assert crop.shape[0] >= 26 and crop.shape[1] >= 16
        inside = image[17:43, 17:33]
        assert np.isin(inside, crop).all()
    assert cut(image, box).shape == (28 + 8, 18 + 8)     # The app's 4 px padding.
    assert cut(image, None) is image


def test_augment_keeps_a_grey_picture_and_every_corner():
    gray = np.full((40, 20), 255, np.uint8)
    gray[:2, :2] = 0
    config = AugmentConfig(rotate_prob=1.0, rotate_degrees=10)
    for seed in range(50):
        out = augment(gray, random.Random(seed), config)
        assert out.dtype == np.uint8 and out.ndim == 2
        assert out.min() < 128         # The dark corner is never turned out of the picture.


def test_collate_adds_start_and_end():
    items = [(np.zeros((20, 10), np.uint8), [5, 6]), (np.zeros((10, 30), np.uint8), [7])]
    pictures, sizes, before, wanted, after = collate(items)
    assert pictures.shape == (2, 1, 32, 32)
    assert before.tolist() == [[START, 5, 6], [START, 7, PAD]]
    assert before.flatten()[wanted].tolist() == [START, 5, 6, START, 7]
    assert after.tolist() == [5, 6, END, 7, END]


def _packs(tmp_path, count=40):
    rng = np.random.default_rng(0)
    _pack(tmp_path, [(rng.integers(0, 255, (int(rng.integers(20, 90)), 30), np.uint8),
                      {"text": "あい"[: 1 + i % 2]}) for i in range(count)])
    return PackSet([tmp_path])


def test_batches_resume_exactly_and_mix_real_and_drawn(tmp_path):
    packs = _packs(tmp_path)
    real, drawn = np.arange(10), np.arange(10, 40)

    def batches(start):
        return list(BlockBatches(packs, real, drawn, batch=4, real_share=0.25, seed=1,
                                 start=start, steps=600))

    whole = batches(0)
    assert len(whole) == 600 and batches(70) == whole[70:] and batches(256) == whole[256:]
    assert np.mean([len(batch) for batch in whole[:512]]) == 4
    picked = np.array([index for batch in whole for index, _ in batch])
    assert abs((picked < 10).mean() - 0.25) < 0.02
    counts = np.bincount([index for batch in whole[:256] for index, _ in batch])
    assert np.ptp(counts[:10]) <= 1 and np.ptp(counts[10:]) <= 1    # All equally often.
    seeds = [seed for batch in whole for _, seed in batch]
    assert len(set(seeds)) == len(seeds)
    with pytest.raises(ValueError):
        BlockBatches(packs, real[:0], drawn[:0], batch=4, real_share=0.5, seed=1, start=0,
                     steps=1)


def test_dataset_items_depend_only_on_the_seed(tmp_path):
    dataset = BlockDataset(_packs(tmp_path), Vocab("あい"), AugmentConfig())
    a, b, c = dataset[(3, 11)], dataset[(3, 11)], dataset[(3, 12)]
    assert np.array_equal(a[0], b[0]) and a[1] == b[1]
    assert a[1] == c[1] and not (a[0].shape == c[0].shape and np.array_equal(a[0], c[0]))
    assert np.array_equal(prepare(np.zeros((5, 5), np.uint8)), np.zeros((32, 32), np.uint8))


def test_hide_letters_spares_the_special_tokens():
    tokens = torch.tensor([[START, 5, 6, 7, END, PAD]] * 200)
    torch.manual_seed(0)
    hidden = loop.hide_letters(tokens, 0.5)
    assert torch.equal(hidden[:, [0, 4, 5]], tokens[:, [0, 4, 5]])
    assert 0.4 < (hidden[:, 1:4] == UNKNOWN).float().mean() < 0.6


def test_usable_leaves_out_unknown_characters_and_long_texts(tmp_path):
    _pack(tmp_path, [(np.zeros((8, 8), np.uint8), {"text": t})
                     for t in ("あい", "あ龍", "あ" * 12, "")])
    assert loop.usable(PackSet([tmp_path]), Vocab("あい"), 12).tolist() == [
        True, False, False, False]


def test_a_missing_gpu_is_an_error_not_a_slow_cpu_run(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="No NVIDIA GPU"):
        loop.open_device("cuda")
    assert loop.open_device("cpu").type == "cpu"


def test_validation_blocks_are_spread_over_the_whole_set(tmp_path):
    packs = _packs(tmp_path)
    assert loop.validation_blocks(packs, 4) == [0, 10, 20, 30]
    assert loop.validation_blocks(packs, None) == list(range(40))


# --- training ---------------------------------------------------------------------------

def _shapes(tmp_path):
    """Two blocks that differ clearly: a bar standing up and one lying down."""
    tall, wide = np.full((48, 32), 255, np.uint8), np.full((48, 32), 255, np.uint8)
    tall[4:44, 12:20] = 0
    wide[20:28, 2:30] = 0
    _pack(tmp_path / "real", [(tall, {"text": "あい", "box": [0, 0, 32, 48]})] * 4)
    _pack(tmp_path / "drawn", [(wide, {"text": "う"})] * 4)
    _pack(tmp_path / "val", [(tall, {"text": "あい", "box": [4, 4, 28, 44]}),
                             (wide, {"text": "う", "box": [4, 4, 28, 44]})])
    still = AugmentConfig(box_jitter=0, stretch=0, rotate_prob=0, tone_prob=0, blur_prob=0,
                          noise_prob=0)
    return loop.TrainConfig(
        run_dir=str(tmp_path / "run"), real=[str(tmp_path / "real")],
        drawn=[str(tmp_path / "drawn")], val=str(tmp_path / "val"), vocab="あいう",
        steps=120, batch_size=4, lr=2e-3, warmup_steps=10, label_smoothing=0.0, hide_prob=0.0,
        round_steps=60, val_blocks=None, workers=0, log_every=20, pretrained=False,
        device="cpu", network={**TINY, "dropout": 0.0}, augment=still)


def test_training_learns_to_read_and_keeps_its_records(tmp_path):
    config = _shapes(tmp_path)
    scores = loop.train(config)
    assert scores["cer"] == 0.0
    run = tmp_path / "run"
    lines = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert [e["step"] for e in lines if "validation" in e] == [60, 120]
    losses = [e["loss"] for e in lines if "loss" in e]
    assert losses[-1] < losses[0] / 5
    model, vocab = loop.load_model(run / "best.pt")
    # A new picture of the bar, as wide as the one it learned from: two pictures are far too
    # few to learn more than where the bar stands.
    tall = np.full((40, 32), 255, np.uint8)
    tall[2:38, 12:20] = 0
    assert read_blocks(model, vocab, [tall])[0].text == "あい"
    assert json.loads((run / "config.json").read_text())["vocab"] == "あいう"


def test_a_stopped_run_goes_on_where_it_stopped(tmp_path, monkeypatch):
    config = _shapes(tmp_path)
    # Every source of chance is on: they all have to go on where they stopped.
    config = replace(config, steps=40, round_steps=20, hide_prob=0.3, augment=AugmentConfig(),
                     network={**config.network, "dropout": 0.1})
    whole = replace(config, run_dir=str(tmp_path / "whole"))
    loop.train(whole)
    real_validate = loop.validate

    def stop(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(loop, "validate", stop)
    with pytest.raises(KeyboardInterrupt):
        loop.train(config)
    assert torch.load(tmp_path / "run" / "last.pt", weights_only=True)["step"] == 20
    monkeypatch.setattr(loop, "validate", real_validate)
    loop.train(config)        # Resumes from last.pt, saved before the failed validation.
    resumed = torch.load(tmp_path / "run" / "last.pt", weights_only=True)["model"]
    straight = torch.load(tmp_path / "whole" / "last.pt", weights_only=True)["model"]
    assert all(torch.allclose(resumed[k].float(), straight[k].float(), atol=1e-4)
               for k in straight)
    with pytest.raises(ValueError, match="another network"):
        loop.train(replace(config, steps=90))


@pytest.mark.parametrize("from_loader", [False, True])
def test_benchmark_goes_on_after_a_batch_that_does_not_fit(tmp_path, monkeypatch, from_loader):
    config = replace(_shapes(tmp_path), steps=100_000)
    real_step = loop.Trainer.step

    def step(self, batch, *args):
        if self.config.batch_size == 8:
            raise torch.cuda.OutOfMemoryError
        return real_step(self, batch, *args)

    monkeypatch.setattr(loop.Trainer, "step", step)
    first, second = benchmark.measure(config, [8, 2], seconds=0.2, from_loader=from_loader)
    assert "fit" in first["error"] and first["batch_size"] == 8
    assert second["blocks_per_s"] > second["steps_per_s"] > 0
    assert {"power_w", "gpu_memory_gb"} <= second.keys() and "error" not in second


def test_benchmark_from_the_command_line(tmp_path, monkeypatch, capsys):
    from training.ocr.__main__ import main
    from training.ocr.synthetic.corpus import Corpus

    config = _shapes(tmp_path)
    (tmp_path / "real").rename(tmp_path / "crops-train")
    (tmp_path / "val").rename(tmp_path / "crops-val")
    Corpus({}, {}, [1], frozenset("あいう")).save(tmp_path / "corpus.json")
    monkeypatch.setattr(loop, "OcrConfig", lambda vocab: OcrConfig(vocab=vocab, **TINY))
    monkeypatch.setattr(benchmark, "OcrConfig", lambda vocab: OcrConfig(vocab=vocab, **TINY))
    assert main(["benchmark", "--out", str(tmp_path), "--drawn", config.drawn[0], "--device",
                 "cpu", "--batch-sizes", "2", "--seconds", "0.1", "--workers", "0"]) == 0
    assert json.loads(capsys.readouterr().out)["batch_size"] == 2


def test_a_checkpoint_with_other_input_is_refused(tmp_path):
    config = replace(_shapes(tmp_path), steps=2, round_steps=2)
    loop.train(config)
    path = tmp_path / "run" / "last.pt"
    state = torch.load(path, weights_only=True)
    del state["input_version"]           # As in trial 1.
    torch.save(state, path)
    with pytest.raises(ValueError, match="input version 1"):
        loop.load_model(path)
    with pytest.raises(ValueError, match="input version 1"):
        loop.train(config)


def test_training_refuses_missing_packs_and_broken_numbers(tmp_path, monkeypatch):
    config = _shapes(tmp_path)
    with pytest.raises(ValueError, match="No packs"):
        loop.train(replace(config, val=str(tmp_path / "none")))
    monkeypatch.setattr(loop.F, "cross_entropy", lambda *a, **k: torch.tensor(float("nan"),
                                                                               requires_grad=True))
    with pytest.raises(FloatingPointError):
        loop.train(replace(config, run_dir=str(tmp_path / "nan")))
    assert not (tmp_path / "nan" / "last.pt").exists()


# --- the app's ONNX file ----------------------------------------------------------------

def test_the_exported_file_reads_like_the_network_in_the_app(tmp_path, capfd):
    """Training, export and the app's provider together, on a network that learned two texts."""
    from PIL import Image

    from image_translator.models.regions import RegionCrop
    from image_translator.providers.ocr import InksightOCRProvider
    from image_translator.providers.weights import WeightSpec, sha256_of

    loop.train(_shapes(tmp_path))
    model, vocab = loop.load_model(tmp_path / "run/best.pt")
    path = onnx_export.export_onnx(model, vocab, tmp_path / "cache/ocr/tiny.onnx")
    rng = np.random.default_rng(0)
    tall = np.full((40, 32), 255, np.uint8)
    tall[2:38, 12:20] = 0
    # Other shapes than the one it was exported with, and a text of the greatest length.
    blocks = [tall, *(rng.integers(0, 256, size, np.uint8) for size in
                      ((8, 8), (30, 90), (200, 40), (400, 500)))]
    capfd.readouterr()
    assert onnx_export.check_onnx(model, vocab, path, blocks) < 1e-3
    # ONNX Runtime warns for every character if the loop's growing sizes are noted as fixed.
    assert "Expected shape" not in capfd.readouterr().err

    provider = InksightOCRProvider(cache_root=tmp_path / "cache")
    provider.weights = WeightSpec("Tiny", "tiny.onnx", "ocr", "", sha256_of(path),
                                  path.stat().st_size)
    result = provider.recognize(RegionCrop(0, Image.fromarray(tall).convert("RGB")))
    want = read_blocks(model, vocab, [tall])[0]
    assert result.text == want.text == "あい"
    assert result.confidence == pytest.approx(want.confidence, abs=1e-3)


def test_writing_stops_at_the_greatest_length(tmp_path):
    vocab = Vocab("あい")
    model = _tiny(len(vocab))
    with torch.no_grad():   # Opposite letters: one always scores above 0, the end token's score.
        model.letters.weight[:4] = 0
        model.letters.weight[5] = -model.letters.weight[4]
    path = onnx_export.export_onnx(model, vocab, tmp_path / "x.onnx")
    block = np.full((40, 32), 200, np.uint8)
    assert len(read_blocks(model, vocab, [block])[0].text) == TINY["max_length"]
    onnx_export.check_onnx(model, vocab, path, [block])


def test_a_file_that_reads_differently_is_refused(tmp_path):
    vocab = Vocab("あい")
    path = onnx_export.export_onnx(_tiny(len(vocab)), vocab, tmp_path / "x.onnx")
    torch.manual_seed(1)
    other = OcrNetwork(OcrConfig(vocab=len(vocab), dropout=0.0, **TINY)).eval()
    with pytest.raises(onnx_export.OnnxCheckError, match="Block 0"):
        onnx_export.check_onnx(other, vocab, path, [np.zeros((40, 32), np.uint8)])


def test_export_from_the_command_line(tmp_path, capsys):
    from training.ocr.__main__ import main

    config = _shapes(tmp_path)
    arguments = ["export", "--run", config.run_dir, "--onnx", str(tmp_path / "x.onnx"),
                 "--out", str(tmp_path)]
    assert main(arguments) == 1 and "best.pt" in capsys.readouterr().err
    loop.train(replace(config, steps=2, round_steps=2))
    (tmp_path / "val").rename(tmp_path / "crops-val")
    assert main(arguments) == 0
    assert "same text on 2 blocks" in capsys.readouterr().out
