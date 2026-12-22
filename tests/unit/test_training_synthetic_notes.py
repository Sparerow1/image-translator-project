"""Unit tests: pen-written notes on synthetic pages (det-v4) (D10)."""

from __future__ import annotations

import random

import cv2
import numpy as np
import pytest
from PIL import ImageFont

from training.detection.dataset.automask import BACKGROUND, TEXT
from training.detection.dataset.export import PageRecord
from training.detection.synthetic import generate, handwriting
from training.detection.synthetic.generate import (
    SyntheticConfig,
    busy_map,
    find_any_free_spots,
    make_synthetic_page,
    place_note,
)
from training.detection.synthetic.handwriting import (
    MIN_LABELLED_INK,
    PenConfig,
    draw_arrow,
    draw_heart,
    labelled_ink,
    render_note,
)

CHARS = "あいうえおかきくけこテストです右左!?ーっ"
CORPUS = ["あいうえおかきくけこ", "テストです"]
NEAT = PenConfig(size_jitter=0, tilt_deg=0, offset=0, drift=0, warp=0, weight_px=0,
                 line_spacing=(1.2, 1.2))


@pytest.fixture
def font(tmp_path, make_font):
    return make_font(tmp_path / "f" / "Test.ttf", CHARS, vertical=True)


def _page(value=250, shape=(600, 500)):
    return (np.full(shape, value, np.uint8), np.full(shape, BACKGROUND, np.uint8),
            np.zeros(shape, bool))


def _parts(ink):
    return cv2.connectedComponents((ink > 0.5).astype(np.uint8))[0] - 1


def _note(font, lines=("ききき",), seed=0, **options):
    options.setdefault("vertical", False)
    return render_note(list(lines), font, 24, rng=random.Random(seed), **options)


# --- The pen ------------------------------------------------------------------

def test_a_neat_pen_draws_the_same_letter_the_same_way(font):
    ink = _note(font, config=NEAT)
    assert _parts(ink) == 3
    letters = [ink[:, x:x + 18] for x in (0, 24, 48)]
    assert np.abs(letters[0] - letters[1]).max() < 0.1
    assert ink.shape[0] == pytest.approx(0.7 * 24, abs=2)      # glyphs are 0.7 em tall


@pytest.mark.parametrize("option", [{"tilt_deg": 20}, {"size_jitter": 0.3}, {"offset": 0.3},
                                    {"drift": 2.0}, {"warp": 0.15}, {"weight_px": 1.5}])
def test_each_kind_of_unevenness_changes_the_note(font, option):
    values = {name: getattr(NEAT, name) for name in PenConfig.__dataclass_fields__}
    uneven = _note(font, config=PenConfig(**{**values, **option}))
    neat = _note(font, config=NEAT)
    assert uneven.shape != neat.shape or np.abs(uneven - neat).max() > 0.3


def test_horizontal_lines_stack_down_and_columns_run_right_to_left(font):
    # あ is the narrowest glyph, こ much wider: they show which line is which.
    rows = _note(font, ["あああ", "こここ"], config=NEAT)
    top, bottom = rows[:len(rows) // 2], rows[len(rows) // 2:]
    assert (bottom > 0.5).sum() > 1.5 * (top > 0.5).sum()
    columns = _note(font, ["あああ", "こここ"], vertical=True, config=NEAT)
    half = columns.shape[1] // 2
    assert columns.shape[0] > columns.shape[1]
    assert (columns[:, :half] > 0.5).sum() > (columns[:, half:] > 0.5).sum()


def test_faint_strokes_are_thickened_until_the_mask_can_label_them(font, monkeypatch):
    real = handwriting._draw_letter

    def hairline(canvas, letter, font_, x, y, tilt, direction):
        layer = np.zeros_like(canvas)
        real(layer, letter, font_, x, y, tilt, direction)
        edge = layer - cv2.erode(layer, np.ones((3, 3), np.uint8))
        np.maximum(canvas, edge, out=canvas)

    monkeypatch.setattr(handwriting, "_draw_letter", hairline)
    assert labelled_ink(_note(font, config=NEAT)) >= MIN_LABELLED_INK
    monkeypatch.setattr(handwriting, "MIN_LABELLED_INK", 0.0)
    assert labelled_ink(_note(font, config=NEAT)) < MIN_LABELLED_INK      # needed the help


def test_labelled_ink_is_the_share_in_half_covered_pixels():
    assert labelled_ink(np.array([[1.0, 0.5, 0.0, 0.5]], np.float32)) == 0.5
    assert labelled_ink(np.zeros((2, 2), np.float32)) == 0.0


def test_arrow_and_heart_are_drawn_apart_from_the_letters(font):
    for seed in range(5):
        plain = _note(font, seed=seed, config=NEAT)
        assert _parts(_note(font, seed=seed, heart=True, config=NEAT)) == _parts(plain) + 1
        arrow = _note(font, seed=seed, arrow=True, config=NEAT)
        assert _parts(arrow) == _parts(plain) + 1
        assert max(np.subtract(arrow.shape, plain.shape)) >= 12        # sticks out


def test_arrow_reaches_from_start_to_end_with_its_head_at_the_end():
    canvas = np.zeros((100, 200), np.uint8)
    draw_arrow(canvas, (20, 50), (180, 50), 3, random.Random(1))
    ys, xs = np.nonzero(canvas)
    assert xs.min() <= 22 and xs.max() >= 178
    spread = [np.ptp(ys[(xs >= a) & (xs < a + 50)]) for a in (20, 130)]
    assert spread[1] > spread[0]


def test_heart_has_about_the_asked_size():
    canvas = np.zeros((100, 100), np.uint8)
    draw_heart(canvas, (50, 50), 40, 2, random.Random(0))
    ys, xs = np.nonzero(canvas)
    assert 32 <= np.ptp(xs) <= 50 and 28 <= np.ptp(ys) <= 50


def test_a_note_with_nothing_to_draw_is_an_error(font):
    with pytest.raises(ValueError, match="Nothing was drawn"):
        _note(font, ["　"])


# --- Notes on a page ----------------------------------------------------------

def test_spots_with_too_much_drawing_are_skipped():
    gray = np.full((200, 400), 250, np.uint8)
    gray[:, 200:][:, ::12] = 0                                 # right half: line art
    gray[:, 203::12] = 0
    busy = busy_map(gray)
    assert busy[:, 230:].mean() > 0.2 and busy[:, :170].mean() == 0
    for seed in range(10):
        [(x, _)] = find_any_free_spots(np.zeros_like(busy), (40, 60), random.Random(seed), 1,
                                       busy, 0.05)
        assert x + 60 <= 230
    assert find_any_free_spots(np.zeros_like(busy), (40, 390), random.Random(0), 1,
                               busy, 0.05) == []


def test_flat_grey_black_and_fine_screentone_are_calm():
    tone = np.full((120, 120), 255, np.uint8)
    tone[::3, ::3] = tone[1::3, ::3] = 0
    for page in (np.full((120, 120), 0, np.uint8), np.full((120, 120), 128, np.uint8), tone):
        assert busy_map(page)[20:-20, 20:-20].mean() == 0


@pytest.mark.parametrize("seed", range(8))
def test_note_is_labelled_inside_its_box_and_marked_occupied(font, seed):
    gray, mask, occupied = _page()
    box, text = place_note(gray, mask, occupied, CORPUS, [font], random.Random(seed),
                           SyntheticConfig(note_box_prob=0.0))
    ys, xs = np.nonzero(mask == TEXT)
    assert text and xs.size
    assert box.x0 <= xs.min() and xs.max() < box.x1 and box.y0 <= ys.min() and ys.max() < box.y1
    assert (gray[mask == TEXT] < 190).all() and (gray[mask != TEXT] > 60).all()
    assert occupied[box.y0:box.y1, box.x0:box.x1].all()


def test_note_on_black_art_stands_out(font):
    for seed in range(4):
        gray, mask, occupied = _page(value=5)
        place_note(gray, mask, occupied, CORPUS, [font], random.Random(seed),
                   SyntheticConfig(note_box_prob=0.0))
        assert gray[mask == TEXT].max() > 200


def test_long_paragraph_loses_lines_until_it_fits(font):
    gray, mask, occupied = _page()
    occupied[:] = True
    occupied[100:240, 100:400] = False
    config = SyntheticConfig(note_paragraph_prob=1.0, note_paragraph_lines=(9, 9),
                             note_paragraph_chars=(8, 8), note_font_px=(20, 20),
                             note_vertical_prob=0.0)
    box, text = place_note(gray, mask, occupied, CORPUS, [font], random.Random(0), config)
    assert box.y0 >= 100 and box.y1 <= 240 and 0 < len(text) < 72


def test_note_that_fits_nowhere_changes_nothing(font):
    gray, mask, occupied = _page()
    occupied[:] = True
    assert place_note(gray, mask, occupied, CORPUS, [font], random.Random(0),
                      SyntheticConfig()) is None
    assert (gray == 250).all() and (mask == BACKGROUND).all()


def test_paragraph_box_is_drawn_but_not_labelled(font):
    gray, mask, occupied = _page(value=128)
    config = SyntheticConfig(note_paragraph_prob=1.0, note_box_prob=1.0)
    box, _ = place_note(gray, mask, occupied, CORPUS, [font], random.Random(0), config)
    assert gray[box.y0 - 2, box.x0 + 3] == 255 and mask[box.y0 - 2, box.x0 + 3] == BACKGROUND


def test_paragraph_box_in_a_gap_that_just_fits_leaves_the_neighbours_alone(font):
    config = SyntheticConfig(note_paragraph_prob=1.0, note_box_prob=1.0, fit_tries=1)
    for seed in range(5):
        gray, mask, occupied = _page(value=128)
        box, _ = place_note(gray, mask, occupied, CORPUS, [font], random.Random(seed), config)
        gap = occupied.copy()                          # exactly the room this note takes
        gray, mask, occupied = _page(value=128)
        occupied[:] = ~gap
        assert place_note(gray, mask, occupied, CORPUS, [font], random.Random(seed), config)
        assert (gray[~gap] == 128).all() and (mask[~gap] == BACKGROUND).all()


def test_tilted_thin_notes_are_still_labelled(font, monkeypatch):
    real = handwriting._draw_letter

    def thin(canvas, letter, font_, x, y, tilt, direction):
        layer = np.zeros_like(canvas)
        real(layer, letter, font_, x, y, tilt, direction)
        edge = layer - cv2.erode(layer, np.ones((3, 3), np.uint8))
        np.maximum(canvas, edge, out=canvas)

    monkeypatch.setattr(handwriting, "_draw_letter", thin)
    flat, tilted = (_note(font, ["きききき"], rotation=r) for r in (0.0, 12.0))
    assert tilted.shape[0] > flat.shape[0] + 8        # it really is tilted
    assert labelled_ink(tilted) >= MIN_LABELLED_INK
    monkeypatch.setattr(generate, "render_note", lambda *a, **k: seen.append(
        render_note(*a, **k)) or seen[-1])
    seen = []
    config = SyntheticConfig(note_paragraph_prob=0.0, note_rotation_deg=15.0)
    for seed in range(6):
        gray, mask, occupied = _page()
        place_note(gray, mask, occupied, CORPUS, [font], random.Random(seed), config)
        assert (mask == TEXT).sum() == (seen[-1] > 0.5).sum()      # not resampled afterwards


@pytest.mark.parametrize("kind", ["arrow", "heart"])
def test_pages_get_notes_with_arrows_and_hearts(font, kind):
    def parts(prob):
        gray, mask, occupied = _page()
        config = SyntheticConfig(note_paragraph_prob=0.0, note_aside_lines=(1, 1),
                                 **{"note_arrow_prob": 0.0, "note_heart_prob": 0.0,
                                    f"note_{kind}_prob": prob})
        place_note(gray, mask, occupied, ["きききききききき"], [font], random.Random(1), config)
        return _parts(mask == TEXT)

    assert parts(1.0) == parts(0.0) + 1               # one more shape, and it is labelled


def test_notes_keep_off_line_art(font):
    config = SyntheticConfig(note_box_prob=0.0)
    for seed in range(5):
        gray, mask, occupied = _page()
        gray[:, 250:][:, ::12] = gray[:, 253::12] = 0            # right half: line art
        placed = place_note(gray, mask, occupied, CORPUS, [font], random.Random(seed), config)
        assert placed is None or placed[0].x1 < 300


def test_white_rim_of_a_note_is_labelled():
    ink = np.zeros((20, 20), np.float32)
    ink[8:12, 8:12] = 1
    block = generate._note_block(ink, "outlined", "あ", random.Random(0))
    assert block.stroke_value == 255 and block.fill_value <= 60
    assert (block.stroke > 0.5).sum() > (block.fill > 0.5).sum() == 16


def test_note_of_blank_glyphs_is_skipped(font, monkeypatch):
    monkeypatch.setattr(handwriting, "_draw_letter", lambda *a: None)
    gray, mask, occupied = _page()
    assert place_note(gray, mask, occupied, CORPUS, [font], random.Random(0),
                      SyntheticConfig()) is None
    assert not occupied.any()


def test_notes_use_handwriting_fonts_when_there_are_some(font, make_font, tmp_path, monkeypatch):
    pen = make_font(tmp_path / "f" / "Yomogi-Regular.ttf", CHARS, vertical=True)
    used = []
    monkeypatch.setattr(generate, "render_note",
                        lambda lines, path, px, **k: used.append(path) or render_note(
                            lines, path, px, **k))
    for seed in range(6):
        place_note(*_page(), CORPUS, [font, pen], random.Random(seed), SyntheticConfig())
    assert set(used) == {pen}


def test_page_gets_the_asked_number_of_notes_clear_of_labels(font, tmp_path):
    gray, mask, _ = _page()
    cv2.imwrite(str(tmp_path / "p.png"), gray)
    cv2.imwrite(str(tmp_path / "m.png"), mask)
    label = [0, 0, 250, 200]
    base = PageRecord(id="B__000_R", image="p.png", mask="m.png", source="manga109", width=500,
                      height=600, boxes=[label], texts=["あ"], box_status=["pass"], book="B",
                      index=0, side="R")
    config = SyntheticConfig(blocks=(0, 0), note_prob=1.0, notes=(3, 3), note_paragraph_prob=0.0)
    _, _, boxes, texts = make_synthetic_page(base, tmp_path, CORPUS, [font], random.Random(2),
                                             config)
    assert len(boxes) == len(texts) == 3
    areas = [label] + [b.as_list() for b in boxes]
    for i, (ax0, ay0, ax1, ay1) in enumerate(areas):
        for bx0, by0, bx1, by1 in areas[i + 1:]:
            assert ax1 <= bx0 or ax0 >= bx1 or ay1 <= by0 or ay0 >= by1


def test_no_text_no_note(font):
    for corpus in (["………"], ["漢字"]):
        assert place_note(*_page(), corpus, [font], random.Random(0), SyntheticConfig()) is None
    assert ImageFont.truetype(str(font), 20)                   # the font itself is fine
