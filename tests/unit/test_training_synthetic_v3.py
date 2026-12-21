"""Unit tests: det-v3 synthetic text (pattern fills, panels, shouts, titles) (D10)."""

from __future__ import annotations

import random

import cv2
import numpy as np
import pytest

from training.detection.__main__ import fill_weights
from training.detection.dataset.automask import BACKGROUND, TEXT
from training.detection.dataset.export import PageRecord
from training.detection.synthetic import generate as synthetic
from training.detection.synthetic.generate import (
    PATTERN_STYLES,
    STYLES,
    SyntheticConfig,
    composite,
    fill_pattern,
    make_synthetic_page,
    render_block,
)

CHARS = "あいうえおかきくけこテストです右左!?ーっ"


@pytest.fixture
def font(tmp_path, make_font):
    return make_font(tmp_path / "f" / "Test.ttf", CHARS)


def _base_page(tmp_path, value=250):
    gray = np.full((500, 400), value, np.uint8)
    mask = np.full((500, 400), BACKGROUND, np.uint8)
    cv2.imwrite(str(tmp_path / "p.png"), gray)
    cv2.imwrite(str(tmp_path / "m.png"), mask)
    return PageRecord(id="B__000_R", image="p.png", mask="m.png", source="manga109",
                      width=400, height=500, boxes=[], texts=[], box_status=[], book="B",
                      index=0, side="R")


def _only(style):
    return tuple(1.0 if name == style else 0.0 for name in STYLES)


@pytest.mark.parametrize("style", PATTERN_STYLES)
def test_pattern_styles_fill_the_letters_with_a_pattern(font, style):
    block = render_block(["あいう"], font, 48, vertical=True, style=style, rng=random.Random(0))
    assert block.pattern is not None and block.pattern.shape == block.fill.shape
    assert set(np.unique(block.pattern)) == {0.0, 1.0}
    assert block.fill_value == 255 and block.stroke_value <= 40


def test_fill_pattern_rejects_a_style_without_pattern():
    with pytest.raises(ValueError):
        fill_pattern("plain", (10, 10), random.Random(0))


def test_composited_pattern_letters_are_dark_and_light_inside_and_fully_text(font):
    block = render_block(["あ"], font, 64, vertical=True, style="screentone",
                         rng=random.Random(1))
    h, w = block.stroke.shape
    gray = np.full((h + 20, w + 20), 255, np.uint8)
    mask = np.zeros_like(gray)
    composite(gray, mask, block, 10, 10)
    inside = gray[10:10 + h, 10:10 + w][block.fill > 0.99]
    assert (inside < 80).any() and (inside > 200).any()   # dots and paper inside letters
    assert (mask[10:10 + h, 10:10 + w][block.stroke > 0.5] == TEXT).all()


def test_panel_letters_are_light_with_no_outline(font):
    block = render_block(["あい"], font, 40, vertical=True, style="panel", rng=random.Random(0))
    assert block.fill_value == block.stroke_value >= 225
    assert np.array_equal(block.fill, block.stroke)
    assert block.pattern is None


def test_panel_page_marks_only_the_light_letters_as_text(tmp_path, font):
    base = _base_page(tmp_path)
    config = SyntheticConfig(blocks=(1, 1), style_weights=_only("panel"), min_contrast=0,
                             placement_tries=400, font_px=(30, 40), blur_prob=0.0,
                             jpeg_quality=(95, 95), rotation_prob=0.0, furigana_prob=0.0)
    drawn = 0
    for seed in range(4):
        gray, mask, boxes, _ = make_synthetic_page(base, tmp_path, ["テストです"], [font],
                                                   random.Random(seed), config)
        for box in boxes:
            drawn += 1
            letters = mask[box.y0:box.y1, box.x0:box.x1] == TEXT
            assert np.median(gray[box.y0:box.y1, box.x0:box.x1][letters]) > 180
        dark = gray < 60
        assert dark.any() and not (mask[dark] == TEXT).any()   # the panel is background
    assert drawn


def test_a_loose_mark_widens_the_block_and_joins_its_text(font):
    plain = render_block(["テスト"], font, 40, vertical=True, style="plain",
                         rng=random.Random(0))
    near = render_block(["テスト"], font, 40, vertical=True, style="plain",
                        rng=random.Random(0), mark="!?", mark_gap=0.2)
    far = render_block(["テスト"], font, 40, vertical=True, style="plain",
                       rng=random.Random(0), mark="!?", mark_gap=1.0)
    assert near.text == "テスト!?"
    assert plain.stroke.shape[1] < near.stroke.shape[1] < far.stroke.shape[1]
    across = render_block(["テスト"], font, 40, vertical=False, style="plain",
                          rng=random.Random(0), mark="!", mark_gap=0.5)
    assert across.stroke.shape[1] > plain.stroke.shape[0]


def test_furigana_above_a_horizontal_line_makes_it_taller(font, monkeypatch):
    monkeypatch.setattr(synthetic, "_HIRAGANA", "あいう")
    args = dict(vertical=False, style="plain", furigana_prob=1.0)
    without = render_block(["テスト"], font, 40, rng=random.Random(0), **args)
    above = render_block(["テスト"], font, 40, rng=random.Random(0), furigana_above=True,
                         **args)
    assert above.stroke.shape[0] > without.stroke.shape[0]
    assert above.text == without.text == "テスト"            # furigana is not label text


def test_shouts_are_short_large_and_end_in_a_mark(tmp_path, font):
    base = _base_page(tmp_path)
    config = SyntheticConfig(blocks=(1, 1), shout_prob=1.0, shout_font_px=(80, 90),
                             shout_chars=(2, 3), min_contrast=0, placement_tries=400,
                             shout_mark_prob=1.0)
    found = 0
    for seed in range(6):
        _, _, boxes, texts = make_synthetic_page(base, tmp_path, ["テストです"], [font],
                                                 random.Random(seed), config)
        for box, text in zip(boxes, texts, strict=True):
            found += 1
            assert 2 <= len(text) <= 3 + 3 + 3            # text + ending + loose mark
            assert text[-1] in "!?ー"
            assert max(box.width, box.height) >= 50
    assert found


def test_framed_titles_keep_the_frame_out_of_the_mask(tmp_path, font):
    base = _base_page(tmp_path, value=200)
    config = SyntheticConfig(blocks=(1, 1), title_prob=1.0, title_frame_prob=1.0,
                             title_furigana_prob=0.0, title_font_px=(40, 48),
                             title_chars=(2, 4), style_weights=_only("plain"), min_contrast=0,
                             placement_tries=400, blur_prob=0.0, jpeg_quality=(95, 95))
    found = 0
    for seed in range(4):
        gray, mask, boxes, texts = make_synthetic_page(base, tmp_path, ["テストです"], [font],
                                                       random.Random(seed), config)
        for box, text in zip(boxes, texts, strict=True):
            found += 1
            assert 2 <= len(text) <= 4
            ring = gray[box.y0 - 4:box.y1 + 4, box.x0 - 4:box.x1 + 4].copy()
            ring[4:-4, 4:-4] = 255
            assert (ring > 240).all()                      # white inside the frame
        assert (gray < 60).sum() > (mask == TEXT).sum() > 0   # border drawn, not text
        assert not (mask[(gray < 60) & (mask != TEXT)] == TEXT).any()
    assert found


def test_zero_weight_new_styles_leave_old_pages_unchanged(tmp_path, font):
    base = _base_page(tmp_path)
    old = SyntheticConfig(min_contrast=0, placement_tries=200)
    padded = SyntheticConfig(min_contrast=0, placement_tries=200,
                             style_weights=(*old.style_weights, 0.0, 0.0, 0.0))
    for seed in range(4):
        a = make_synthetic_page(base, tmp_path, ["テストです"], [font], random.Random(seed), old)
        b = make_synthetic_page(base, tmp_path, ["テストです"], [font], random.Random(seed),
                                padded)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
        assert a[2] == b[2] and a[3] == b[3]


def test_too_many_style_weights_are_refused(tmp_path, font):
    config = SyntheticConfig(style_weights=(1.0,) * (len(STYLES) + 1))
    with pytest.raises(ValueError):
        make_synthetic_page(_base_page(tmp_path), tmp_path, ["テストです"], [font],
                            random.Random(0), config)


def test_fill_weights_start_from_the_defaults():
    assert fill_weights([]) is None
    weights = dict(zip(STYLES, fill_weights(["panel=0.2", "plain=1"]), strict=True))
    assert weights["panel"] == 0.2 and weights["plain"] == 1.0
    assert weights["outlined"] == SyntheticConfig().style_weights[1]
    assert weights["screentone"] == weights["crosshatch"] == 0.0
    for bad in (["neon=1"], ["panel"], ["panel=x"]):
        with pytest.raises(ValueError):
            fill_weights(bad)
