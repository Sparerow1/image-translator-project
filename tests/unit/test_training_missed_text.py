"""Unit tests: losses, scores and synthetic options aimed at missed text (D10, det-v2)."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from training.detection.dataset.automask import BACKGROUND, IGNORE, TEXT
from training.detection.evaluate.scores import Scores
from training.detection.model.inference import Detections
from training.detection.model.losses import (
    BatchTargets,
    LossConfig,
    detector_loss,
    ignore_points,
    image_targets,
    mask_loss,
)
from training.detection.model.network import DetectorConfig, TextDetector

# ---- box head: ignore regions ----------------------------------------------


def test_ignore_points_are_those_inside_any_region():
    points = torch.tensor([[4.0, 4.0], [20.0, 20.0], [50.0, 5.0]])
    inside = ignore_points(points, torch.tensor([[0.0, 0.0, 10.0, 10.0], [40.0, 0.0, 60.0, 9.0]]))
    assert inside.tolist() == [True, False, True]
    assert not ignore_points(points, None).any()
    assert not ignore_points(points, torch.zeros(0, 4)).any()


def test_positive_points_are_never_ignored():
    box = torch.tensor([[8.0, 8.0, 56.0, 56.0]])
    everything = torch.tensor([[0.0, 0.0, 64.0, 64.0]])
    labels, _, _, ignore = image_targets(box, 64, 64, ignore_boxes=everything)
    assert labels.any()
    assert not (ignore & labels).any()
    assert ignore.sum() == (~labels).sum()  # every other point is "don't know"


@pytest.fixture(scope="module")
def small_model():
    torch.manual_seed(0)
    return TextDetector(DetectorConfig(pyramid_channels=16, head_convs=1, mask_channels=8))


def test_ignored_points_get_no_score_loss(small_model):
    out = small_model.train()(torch.rand(1, 1, 64, 64))
    box = torch.tensor([[8.0, 8.0, 24.0, 56.0]])
    masks = torch.zeros(1, 64, 64, dtype=torch.uint8)
    plain = BatchTargets.stack([image_targets(box, 64, 64)])
    everything = BatchTargets.stack([image_targets(box, 64, 64,
                                                   ignore_boxes=torch.tensor([[0.0, 0, 64, 64]]))])
    ignored = detector_loss(out, [box], masks, targets=everything)
    normal = detector_loss(out, [box], masks, targets=plain)
    assert float(ignored["score"]) < float(normal["score"])
    # Only the positive points are left: the loss is their focal loss alone.
    from torchvision.ops import sigmoid_focal_loss

    score = torch.cat([s.flatten(2).transpose(1, 2) for s in out.scores], 1).squeeze(2).float()
    labels = everything.labels
    expected = (sigmoid_focal_loss(score, labels.float(), reduction="none")[labels].sum()
                / labels.sum())
    assert float(ignored["score"]) == pytest.approx(float(expected.detach()), rel=1e-5)
    assert float(ignored["box"]) == pytest.approx(float(normal["box"]), rel=1e-6)


# ---- mask loss --------------------------------------------------------------


def _masks():
    masks = torch.full((1, 8, 8), BACKGROUND, dtype=torch.uint8)
    masks[0, 2:6, 2:6] = TEXT
    masks[0, 0, :] = IGNORE
    return masks


def test_default_mask_loss_is_the_old_bce_plus_dice():
    torch.manual_seed(1)
    logits, masks = torch.randn(1, 1, 8, 8), _masks()
    bce, dice = mask_loss(logits, masks)
    valid = (masks != IGNORE).unsqueeze(1).float()
    target = (masks == TEXT).unsqueeze(1).float()
    old_bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * valid
               ).sum() / valid.sum()
    prob = torch.sigmoid(logits) * valid
    inter = (prob * target).sum()
    old_dice = 1 - (2 * inter + 1) / (prob.sum() + (target * valid).sum() + 1)
    assert float(bce) == pytest.approx(float(old_bce), rel=1e-6)
    assert float(dice) == pytest.approx(float(old_dice), rel=1e-6)


def _miss_and_false_alarm_logits(masks):
    """Two predictions with the same number of wrong pixels: 8 missed text
    pixels vs 8 extra background pixels."""
    sure = 12.0
    truth = torch.where(masks == TEXT, sure, -sure).float().unsqueeze(1)
    missed = truth.clone()
    missed[0, 0, 2, 2:6] = -sure
    missed[0, 0, 3, 2:6] = -sure
    extra = truth.clone()
    extra[0, 0, 6, 0:8] = sure
    return missed, extra


def test_recall_leaning_losses_punish_missed_text_more_than_false_alarms():
    masks = _masks()
    missed, extra = _miss_and_false_alarm_logits(masks)
    plain = LossConfig()
    lean = LossConfig(mask_pos_weight=3.0, tversky_beta=0.7)
    bce_m, ov_m = mask_loss(missed, masks, plain)
    bce_e, ov_e = mask_loss(extra, masks, plain)
    assert float(bce_m) == pytest.approx(float(bce_e), rel=1e-3)  # plain: equal cost
    lbce_m, lov_m = mask_loss(missed, masks, lean)
    lbce_e, lov_e = mask_loss(extra, masks, lean)
    assert float(lbce_m) > 2 * float(lbce_e)
    assert float(lov_m) > float(lov_e)
    assert float(lov_m) > float(ov_m)  # beta 0.7 weighs misses up vs Dice


def test_a_perfect_mask_has_no_overlap_loss_at_any_beta():
    masks = _masks()
    perfect = torch.where(masks == TEXT, 30.0, -30.0).float().unsqueeze(1)
    for beta in (0.3, 0.5, 0.8):
        assert float(mask_loss(perfect, masks, LossConfig(tversky_beta=beta))[1]) < 1e-3


# ---- scores -----------------------------------------------------------------


def _det(mask: np.ndarray, boxes=()) -> Detections:
    return Detections(np.asarray(boxes, np.float32).reshape(-1, 4),
                      np.ones(len(boxes), np.float32), mask.astype(np.float32))


def test_one_pixel_edge_shift_is_forgiven_by_mask_f1_1px():
    truth = np.full((40, 40), BACKGROUND, np.uint8)
    truth[10:30, 10:13] = TEXT                     # a 3-px stroke
    shifted = np.zeros((40, 40))
    shifted[10:30, 11:14] = 1                      # same stroke, 1 px to the right
    scores = Scores()
    scores.add("p", _det(shifted), np.array([[10, 10, 13, 30]], np.float32), truth)
    summary = scores.summary()
    assert summary["mask_f1"] == pytest.approx(2 / 3, rel=1e-6)
    assert summary["mask_f1_1px"] == pytest.approx(1.0)


def test_block_recall_counts_labelled_blocks_the_model_skips():
    truth = np.full((60, 60), BACKGROUND, np.uint8)
    truth[5:25, 5:15] = TEXT                       # block A: 200 px
    truth[35:55, 40:50] = TEXT                     # block B: 200 px
    truth[0:3, 55:58] = TEXT                       # block C: 9 px, too small to count
    pred = np.zeros((60, 60))
    pred[5:25, 5:15] = 1                           # A fully marked, B skipped
    boxes = np.array([[5, 5, 15, 25], [40, 35, 50, 55], [55, 0, 58, 3]], np.float32)
    scores = Scores()
    scores.add("p", _det(pred, boxes[:2]), boxes, truth)
    summary = scores.summary()
    assert scores.blocks == 2 and scores.blocks_found == 1
    assert summary["block_recall"] == 0.5
    expected = (summary["box_f1"] + summary["mask_f1_1px"] + summary["block_recall"]) / 3
    assert summary["score_v2"] == pytest.approx(expected)


def test_a_half_marked_block_counts_as_found():
    truth = np.full((30, 30), BACKGROUND, np.uint8)
    truth[0:20, 0:10] = TEXT
    pred = np.zeros((30, 30))
    pred[0:10, 0:10] = 1
    scores = Scores()
    scores.add("p", _det(pred), np.array([[0, 0, 10, 20]], np.float32), truth)
    assert scores.blocks_found == 1


# ---- synthetic options ------------------------------------------------------


def test_font_style_comes_from_the_source_list():
    from training.detection.synthetic.fonts import FONT_SOURCES, font_style

    assert font_style(Path("/x/Yomogi-Regular.ttf")) == "handwriting"
    assert font_style(Path("/x/RampartOne-Regular.ttf")) == "decorated"
    assert font_style(Path("/x/Unknown.ttf")) == "other"
    assert {s.style for s in FONT_SOURCES} >= {"handwriting", "decorated", "display"}


def test_pick_font_follows_style_weights():
    from training.detection.synthetic.generate import SyntheticConfig, pick_font

    fonts = [Path("NotoSansJP.ttf"), Path("Yomogi-Regular.ttf"), Path("KleeOne-SemiBold.ttf")]
    rng = random.Random(0)
    plain = [pick_font(fonts, rng, SyntheticConfig()).name for _ in range(600)]
    weighted_config = SyntheticConfig(font_style_weights=(("handwriting", 9.0),))
    weighted = [pick_font(fonts, rng, weighted_config).name for _ in range(600)]
    share = lambda picks: sum(p != "NotoSansJP.ttf" for p in picks) / len(picks)  # noqa: E731
    assert 0.55 < share(plain) < 0.78          # about 2/3
    assert share(weighted) > 0.9               # about 18/19


def _base_page(tmp_path):
    import cv2

    from training.detection.dataset.export import PageRecord

    gray = np.full((400, 300), 250, np.uint8)
    mask = np.full((400, 300), BACKGROUND, np.uint8)
    cv2.imwrite(str(tmp_path / "p.png"), gray)
    cv2.imwrite(str(tmp_path / "m.png"), mask)
    return PageRecord(id="B__000_R", image="p.png", mask="m.png", source="manga109",
                      width=300, height=400, boxes=[], texts=[], box_status=[], book="B",
                      index=0, side="R")


def test_synthetic_text_keeps_off_the_avoid_regions(tmp_path, make_font):
    from training.detection.synthetic.generate import SyntheticConfig, make_synthetic_page

    font = make_font(tmp_path / "T.ttf", "右左テキストです")
    base = _base_page(tmp_path)
    avoid = [[0, 0, 300, 200]]                    # top half holds unlabelled text
    config = SyntheticConfig(blocks=(6, 6), min_contrast=0, placement_tries=200,
                             font_px=(14, 20))
    for seed in range(5):
        _, mask, boxes, _ = make_synthetic_page(base, tmp_path, ["テキストです"], [font],
                                                random.Random(seed), config, avoid)
        assert boxes and all(b.y0 >= 200 for b in boxes)
        assert not (mask[:200] == TEXT).any()


def test_big_text_blocks_are_one_short_line_of_large_letters(tmp_path, make_font):
    from training.detection.synthetic.generate import SyntheticConfig, make_synthetic_page

    font = make_font(tmp_path / "T.ttf", "右左テキストです")
    base = _base_page(tmp_path)
    config = SyntheticConfig(blocks=(1, 1), min_contrast=0, placement_tries=400,
                             big_text_prob=1.0, big_font_px=(80, 90), big_chars=(2, 3),
                             rotation_prob=0.0, furigana_prob=0.0)
    found = 0
    for seed in range(6):
        _, _, boxes, texts = make_synthetic_page(base, tmp_path, ["テキストです"], [font],
                                                 random.Random(seed), config)
        for box, text in zip(boxes, texts, strict=True):
            found += 1
            assert 2 <= len(text) <= 3
            # The test font's glyphs are thin bars 0.7 em tall, so one letter
            # at >= 80 px is >= 56 px tall (at the normal 14-64 px it is <= 45).
            assert max(box.width, box.height) >= 50
    assert found
