"""Unit tests: det-v4 synthetic text (large lettering, side columns) (D10)."""

from __future__ import annotations

import random

import cv2
import numpy as np
import pytest

from training.detection.dataset.automask import BACKGROUND, TEXT
from training.detection.dataset.export import PageRecord
from training.detection.synthetic.generate import (
    STYLES,
    RenderedBlock,
    SyntheticConfig,
    find_any_free_spot,
    make_synthetic_page,
    place_lettering,
    place_side_text,
    visible_share,
)

CHARS = "あいうえおかきくけこテストです右左!?ーっ"
CORPUS = ["あいうえおかきくけこ", "テストです"]


@pytest.fixture
def font(tmp_path, make_font):
    return make_font(tmp_path / "f" / "Test.ttf", CHARS, vertical=True)


def _page(value=250, shape=(1000, 700)):
    return (np.full(shape, value, np.uint8), np.full(shape, BACKGROUND, np.uint8),
            np.zeros(shape, bool))


def _only(style):
    return tuple(1.0 if name == style else 0.0 for name in STYLES)


def _inside(mask, box):
    """Every text pixel lies in ``box``, and there are some."""
    ys, xs = np.nonzero(mask == TEXT)
    return ys.size > 0 and box.x0 <= xs.min() and xs.max() < box.x1 \
        and box.y0 <= ys.min() and ys.max() < box.y1


def test_any_free_spot_finds_the_only_gap():
    occupied = np.ones((60, 80), bool)
    occupied[20:30, 50:65] = False
    assert find_any_free_spot(occupied, (10, 15), random.Random(0)) == (50, 20)
    assert find_any_free_spot(occupied, (11, 15), random.Random(0)) is None
    assert find_any_free_spot(occupied, (61, 5), random.Random(0)) is None
    assert find_any_free_spot(np.zeros((60, 80), bool), (60, 80), random.Random(0)) == (0, 0)


@pytest.mark.parametrize("seed", range(6))
def test_lettering_is_large_and_labelled(font, seed):
    gray, mask, occupied = _page()
    config = SyntheticConfig(lettering_style_weights=_only("plain"), rotation_prob=0.0,
                             lettering_font_px=(80, 120))
    box, text = place_lettering(gray, mask, occupied, CORPUS, [font], random.Random(seed), config)
    assert text and _inside(mask, box)
    assert max(box.width, box.height) >= 80           # at least two letters of 80 px or more
    assert (gray[mask == TEXT] < 140).all()           # exactly the black letters are labelled
    assert (gray[mask != TEXT] > 60).all()            # (soft letter edges aside)
    assert occupied[box.y0:box.y1, box.x0:box.x1].all()


def test_lettering_shrinks_to_fit_but_not_below_the_minimum(font):
    config = SyntheticConfig(lettering_style_weights=_only("plain"), rotation_prob=0.0,
                             lettering_font_px=(40, 200), lettering_lines=(1, 1),
                             lettering_chars=(4, 4), fit_tries=20)
    gray, mask, occupied = _page()
    occupied[:] = True
    occupied[300:600, 200:500] = False                # room for four letters of ~60 px
    box, _ = place_lettering(gray, mask, occupied, CORPUS, [font], random.Random(1), config)
    assert box.x0 >= 200 and box.x1 <= 500 and box.y0 >= 300 and box.y1 <= 600
    occupied[:] = True
    occupied[300:350, 200:250] = False                # too small even at 40 px
    before = gray.copy()
    assert place_lettering(gray, mask, occupied, CORPUS, [font], random.Random(1), config) is None
    assert np.array_equal(gray, before)


def test_black_lettering_on_black_art_gets_a_white_outline(font):
    gray, mask, occupied = _page(value=10)
    config = SyntheticConfig(lettering_style_weights=_only("plain"))
    box, _ = place_lettering(gray, mask, occupied, CORPUS, [font], random.Random(0), config)
    assert gray[box.y0:box.y1, box.x0:box.x1].max() > 240


def test_visible_share_counts_the_letters_lost_in_dark_art():
    ink = np.ones((40, 100), np.float32)
    block = RenderedBlock(ink, ink, 0, 0, "x")
    page = np.full((40, 100), 255, np.uint8)
    page[:, :50] = 0                                  # left half lies on black
    assert visible_share(page, block, 1.0, SyntheticConfig()) == pytest.approx(0.5, abs=0.05)


@pytest.mark.parametrize("title", [0.0, 1.0])
@pytest.mark.parametrize("seed", range(8))
def test_side_text_is_a_tall_column_at_a_page_edge(font, seed, title):
    gray, mask, occupied = _page()
    config = SyntheticConfig(side_title_prob=title)
    box, _ = place_side_text(gray, mask, occupied, CORPUS, [font], random.Random(seed), config)
    assert _inside(mask, box)
    assert box.height >= 2 * box.width and box.height >= 0.15 * 1000
    widest = config.side_title_font_px[1] * 0.2 + 0.03 * 700
    assert min(box.x0, 700 - box.x1) <= widest + 1


def test_black_strip_is_not_labelled_and_reaches_the_page_edge(font):
    config = SyntheticConfig(side_strip_prob=1.0)
    strips = 0
    for seed in range(12):
        gray, mask, occupied = _page()
        box, _ = place_side_text(gray, mask, occupied, CORPUS, [font], random.Random(seed), config)
        edge = 0 if box.x0 < 350 else 699
        if gray[(box.y0 + box.y1) // 2, edge] <= 40:
            strips += 1
            assert (gray[mask == TEXT] > 110).all()   # only the white letters are text
            assert (mask[:, edge] != TEXT).all()
    assert strips


def test_side_text_leaves_a_page_with_no_free_edge_alone(font):
    gray, mask, occupied = _page()
    occupied[:, :100] = occupied[:, -100:] = True
    before = gray.copy()
    assert place_side_text(gray, mask, occupied, CORPUS, [font], random.Random(0),
                           SyntheticConfig()) is None
    assert np.array_equal(gray, before) and not (mask == TEXT).any()


def test_page_keeps_both_kinds_off_labels_and_avoid_regions(font, tmp_path):
    gray, mask, _ = _page()
    cv2.imwrite(str(tmp_path / "p.png"), gray)
    cv2.imwrite(str(tmp_path / "m.png"), mask)
    base = PageRecord(id="B__000_R", image="p.png", mask="m.png", source="manga109", width=700,
                      height=1000, boxes=[[0, 0, 200, 500]], texts=["あ"], box_status=["pass"],
                      book="B", index=0, side="R")
    config = SyntheticConfig(blocks=(0, 0), lettering_prob=1.0, side_text_prob=1.0,
                             lettering_font_px=(40, 90))
    both = 0
    for seed in range(8):
        _, _, boxes, texts = make_synthetic_page(base, tmp_path, CORPUS, [font],
                                                 random.Random(seed), config,
                                                 avoid=[[500, 600, 700, 1000]])
        assert len(boxes) == len(texts)
        both += len(boxes) == 2
        for i, a in enumerate(boxes):
            others = [b.as_list() for b in boxes[i + 1:]]
            others += [[0, 0, 200, 500], [500, 600, 700, 1000]]
            for x0, y0, x1, y1 in others:
                assert a.x1 <= x0 or a.x0 >= x1 or a.y1 <= y0 or a.y0 >= y1
    assert both >= 4


def test_cli_passes_both_options_on(monkeypatch, tmp_path, font):
    from training.detection import __main__ as cli
    from training.detection.synthetic import generate

    seen = {}
    monkeypatch.setattr(generate, "make_synthetic_set",
                        lambda *a, **k: seen.update(k) or 0)
    assert cli.main(["synthetic", "--out", str(tmp_path), "--font-dir", str(font.parent),
                     "--lettering-prob", "0.3", "--side-text-prob", "0.2"]) == 0
    assert (seen["config"].lettering_prob, seen["config"].side_text_prob) == (0.3, 0.2)
