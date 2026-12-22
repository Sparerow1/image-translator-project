"""Unit tests: det-v4 synthetic text (large lettering, side columns) (D10)."""

from __future__ import annotations

import random

import cv2
import numpy as np
import pytest
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen

from training.detection.dataset.automask import BACKGROUND, TEXT
from training.detection.dataset.export import PageRecord
from training.detection.synthetic import generate
from training.detection.synthetic.generate import (
    STYLES,
    RenderedBlock,
    SyntheticConfig,
    find_any_free_spots,
    is_readable,
    make_synthetic_page,
    place_lettering,
    place_note,
    place_side_text,
    render_block,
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
    assert find_any_free_spots(occupied, (10, 15), random.Random(0), 3) == [(50, 20)]
    assert find_any_free_spots(occupied, (11, 15), random.Random(0), 3) == []
    assert find_any_free_spots(occupied, (61, 5), random.Random(0), 3) == []
    assert find_any_free_spots(np.zeros((60, 80), bool), (60, 80), random.Random(0), 3) == [(0, 0)]
    several = find_any_free_spots(np.zeros((60, 80), bool), (10, 15), random.Random(0), 4)
    assert len(set(several)) == 4                     # different spots, all on the page
    assert all(0 <= x <= 65 and 0 <= y <= 50 for x, y in several)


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


def _row_of_letters(count, value=0):
    """``count`` square 40 px "letters" in a row, 50 px apart."""
    ink = np.zeros((40, 50 * count), np.float32)
    for i in range(count):
        ink[:, 50 * i:50 * i + 40] = 1
    return RenderedBlock(ink, ink, value, value, "x" * count)


def test_one_lost_letter_makes_a_long_block_unreadable():
    block = _row_of_letters(25)
    page = np.full(block.stroke.shape, 255, np.uint8)
    config = SyntheticConfig()
    assert is_readable(page, block, 40, 1.0, config)
    page[:, 500:540] = 0                              # the 11th letter lies on black
    assert visible_share(page, block, 1.0, config) >= config.min_visible_share
    assert not is_readable(page, block, 40, 1.0, config)


def test_a_small_dark_line_under_a_letter_stays_readable():
    block = _row_of_letters(5)
    page = np.full(block.stroke.shape, 255, np.uint8)
    page[:, 100:104] = 0                              # a tenth of one letter
    assert is_readable(page, block, 40, 1.0, SyntheticConfig())


def test_nothing_drawn_is_not_readable():
    ink = np.zeros((40, 40), np.float32)
    page = np.full((40, 40), 255, np.uint8)
    assert not is_readable(page, RenderedBlock(ink, ink, 0, 0, ""), 40, 1.0, SyntheticConfig())


def test_black_lettering_never_vanishes_in_black_bars(font):
    """Regression: black letters crossing a black bar were labelled but invisible."""
    config = SyntheticConfig(lettering_style_weights=_only("plain"), rotation_prob=0.0,
                             lettering_font_px=(72, 100))
    placed = 0
    for seed in range(25):
        gray, mask, occupied = _page()
        for y in range(150, 1000, 300):
            gray[y:y + 60] = 0
        before = gray.copy()
        if place_lettering(gray, mask, occupied, CORPUS, [font], random.Random(seed), config):
            placed += 1
            assert (before[mask == TEXT] == 0).mean() <= 0.06     # letters lying on a bar
    assert placed >= 10


def _most_hidden(page, block, x, y, size):
    """Largest hidden share of any ``size`` px square of ``block`` with a fair bit of ink.

    Measured on the bare ``page``, apart from the code under test.
    """
    h, w = block.stroke.shape
    ink = block.stroke > 0.5
    if block.stroke_value != block.fill_value:
        ink &= block.fill <= 0.5                      # the outline borders the art
    hidden = ink & (np.abs(page[y:y + h, x:x + w].astype(int) - block.stroke_value) < 60)
    squares = [(ink[r:r + size, c:c + size].sum(), hidden[r:r + size, c:c + size].sum())
               for r in range(0, h, size // 2) for c in range(0, w, size // 2)]
    most = max(n for n, _ in squares)
    return max(lost / n for n, lost in squares if n >= 0.4 * most)


@pytest.mark.parametrize("kind", ["side text", "note"])
def test_small_text_never_loses_a_letter_in_black_bars(font, monkeypatch, kind):
    """Regression: a letter on a black bar was labelled but invisible."""
    drawn = []
    real = generate.composite
    monkeypatch.setattr(generate, "composite",
                        lambda gray, mask, block, x, y: drawn.append((block, x, y))
                        or real(gray, mask, block, x, y))
    place = place_side_text if kind == "side text" else place_note
    config = SyntheticConfig(side_strip_prob=0.0, side_title_prob=0.0, note_box_prob=0.0,
                             side_editorial_font_px=(18, 20), note_font_px=(28, 30),
                             note_paragraph_prob=1.0, note_max_busy=0.3,
                             note_paragraph_lines=(2, 3), note_paragraph_chars=(6, 9),
                             margin_px=40 if kind == "note" else 6)
    # Side text: one thin bar, so a lost letter is under 5 % of the long column.
    shape, bars, thick, square = ((1000, 700), [500], 22, 20) if kind == "side text" \
        else ((600, 500), [100, 360], 45, 30)
    for seed in range(30):
        gray, mask, occupied = _page(shape=shape)
        for y in bars:
            gray[y:y + thick] = 0
        before = gray.copy()
        count = len(drawn)
        if place(gray, mask, occupied, CORPUS, [font], random.Random(seed), config):
            assert len(drawn) == count + 1
            assert _most_hidden(before, *drawn[-1], square) <= 0.5, seed
    assert len(drawn) >= 15


def test_only_the_strip_that_was_used_stays_on_the_page(font):
    """Strips tried and given up are painted over with the art again."""
    # A high contrast limit: many grey strips are given up.
    config = SyntheticConfig(side_strip_prob=1.0, furigana_prob=0.0, min_contrast=130)
    for seed in range(40):
        gray, mask, occupied = _page(value=60)            # unlike any strip
        placed = place_side_text(gray, mask, occupied, CORPUS, [font], random.Random(seed), config)
        if placed is None:
            assert (gray == 60).all()
            continue
        box = placed[0]
        rows = np.flatnonzero((gray != 60).any(axis=1))
        above, below = box.y0 - rows[0], rows[-1] + 1 - box.y1
        assert above == below and 6 <= above <= 24, seed       # one strip, text centred in it


@pytest.mark.parametrize("title", [0.0, 1.0])
@pytest.mark.parametrize("seed", range(8))
def test_side_text_is_a_tall_column_at_a_page_edge(font, seed, title):
    gray, mask, occupied = _page()
    config = SyntheticConfig(side_title_prob=title)
    box, _ = place_side_text(gray, mask, occupied, CORPUS, [font], random.Random(seed), config)
    assert _inside(mask, box)
    assert box.height >= 2 * box.width and box.height >= 0.15 * 1000
    assert occupied[box.y0:box.y1, box.x0:box.x1].all()   # later text keeps off it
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


def _crossing_font(path):
    """A font whose あ is one contour that crosses itself, as in brush-like fonts."""
    names = [".notdef", "loop"]
    pen = TTGlyphPen(None)
    pen.moveTo((100, 100))
    for point in ((100, 500), (900, 500), (900, 800), (500, 800), (500, 100)):
        pen.lineTo(point)
    pen.closePath()
    builder = FontBuilder(1000, isTTF=True)
    builder.setupGlyphOrder(names)
    builder.setupCharacterMap({ord("あ"): "loop"})
    builder.setupGlyf({".notdef": TTGlyphPen(None).glyph(), "loop": pen.glyph()})
    builder.setupHorizontalMetrics({name: (1000, 0) for name in names})
    builder.setupHorizontalHeader(ascent=900, descent=-100)
    builder.setupNameTable({"familyName": "Loop", "styleName": "Regular"})
    builder.setupOS2()
    builder.setupPost()
    builder.save(str(path))
    return path


def test_outlined_letters_that_cross_themselves_have_no_label_holes(tmp_path):
    looped = _crossing_font(tmp_path / "Loop.ttf")

    def holes(solid):
        block = render_block(["あ"], looped, 160, vertical=False, style="outlined",
                             rng=random.Random(0), solid=solid)
        return int(((block.fill > 0.5) & (block.stroke <= 0.5)).sum())

    assert holes(False) > 0                           # the font really shows the problem
    assert holes(True) == 0
    gray, mask, occupied = _page(value=128)
    config = SyntheticConfig(lettering_style_weights=_only("outlined"))
    place_lettering(gray, mask, occupied, ["ああああ"], [looped], random.Random(0), config)
    assert (mask == TEXT).any() and (mask[gray < 60] == TEXT).all()


def test_nothing_is_drawn_from_rng_when_both_kinds_are_off(font, tmp_path):
    gray, mask, _ = _page()
    cv2.imwrite(str(tmp_path / "p.png"), gray)
    cv2.imwrite(str(tmp_path / "m.png"), mask)
    base = PageRecord(id="B__000_R", image="p.png", mask="m.png", source="manga109", width=700,
                      height=1000, boxes=[], texts=[], box_status=[], book="B", index=0, side="R")
    config = SyntheticConfig(blocks=(0, 0), blur_prob=0.0)
    used, expected = random.Random(3), random.Random(3)
    make_synthetic_page(base, tmp_path, CORPUS, [font], used, config)
    expected.randint(*config.blocks)                  # block count, blur, JPEG quality only
    expected.random()
    expected.randint(*config.jpeg_quality)
    assert used.getstate() == expected.getstate()


def test_side_text_tries_the_other_edge(font):
    for blocked, free_left in ((slice(0, 350), False), (slice(350, 700), True)):
        for seed in range(4):
            gray, mask, occupied = _page()
            occupied[:, blocked] = True
            box, _ = place_side_text(gray, mask, occupied, CORPUS, [font], random.Random(seed),
                                     SyntheticConfig())
            assert (box.x1 <= 350) == free_left


def test_side_text_is_shortened_to_fit(font):
    gray, mask, occupied = _page()
    occupied[:] = True
    occupied[200:620] = False
    config = SyntheticConfig(side_height=(0.9, 0.9), side_title_prob=0.0)
    box, _ = place_side_text(gray, mask, occupied, CORPUS, [font], random.Random(0), config)
    assert box.y0 >= 200 and box.y1 <= 620


def test_text_without_letters_is_not_used(font, make_font, tmp_path):
    dots = make_font(tmp_path / "f" / "Dots.ttf", "…あい", vertical=True)
    gray, mask, occupied = _page()
    config = SyntheticConfig()
    assert place_side_text(gray, mask, occupied, ["………"], [dots], random.Random(0), config) is None
    assert place_lettering(gray, mask, occupied, ["………"], [dots], random.Random(0), config) is None


def test_panel_lettering_is_white_on_a_drawn_dark_box(font):
    gray, mask, occupied = _page()
    config = SyntheticConfig(lettering_style_weights=_only("panel"), rotation_prob=0.0)
    box, _ = place_lettering(gray, mask, occupied, CORPUS, [font], random.Random(0), config)
    assert gray[box.y0 - 8, box.x0 - 8] <= 40 and mask[box.y0 - 8, box.x0 - 8] == BACKGROUND
    assert (gray[mask == TEXT] > 110).all()


def test_lettering_uses_the_configured_lines_and_spacing(font):
    def width(lines, spacing):
        gray, mask, occupied = _page()
        config = SyntheticConfig(lettering_style_weights=_only("plain"), rotation_prob=0.0,
                                 lettering_font_px=(60, 60), lettering_lines=(lines, lines),
                                 lettering_chars=(3, 3), lettering_vertical_prob=1.0,
                                 lettering_line_spacing=(spacing, spacing))
        return place_lettering(gray, mask, occupied, ["あああ"], [font], random.Random(0),
                               config)[0].width

    assert width(3, 1.0) - width(1, 1.0) == 120       # two more columns, one em apart
    assert width(3, 1.5) - width(1, 1.5) == 180


def test_cli_passes_the_options_on(monkeypatch, tmp_path, font):
    from training.detection import __main__ as cli
    from training.detection.synthetic import generate

    seen = {}
    monkeypatch.setattr(generate, "make_synthetic_set",
                        lambda *a, **k: seen.update(k) or 0)
    assert cli.main(["synthetic", "--out", str(tmp_path), "--font-dir", str(font.parent),
                     "--lettering-prob", "0.3", "--side-text-prob", "0.2",
                     "--note-prob", "0.1"]) == 0
    config = seen["config"]
    assert (config.lettering_prob, config.side_text_prob, config.note_prob) == (0.3, 0.2, 0.1)
