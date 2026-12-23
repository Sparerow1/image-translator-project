"""Unit tests: title letters with several borders or tones (D10, det-v4)."""

from __future__ import annotations

import random

import cv2
import numpy as np
import pytest

from training.detection.__main__ import fill_weights
from training.detection.dataset.automask import BACKGROUND, TEXT
from training.detection.dataset.export import PageRecord, write_image
from training.detection.synthetic import generate
from training.detection.synthetic.generate import (
    STYLES,
    SyntheticConfig,
    composite,
    is_readable,
    make_synthetic_page,
    place_lettering,
    render_block,
)
from training.detection.synthetic.title_styles import (
    TITLE_STYLES,
    TitleLook,
    cast_shadow,
    choose_look,
    ramp,
)

CHARS = "あいうえおかきくけこテストです右左!?ーっ"
CORPUS = ["あいうえおかきくけこ", "テストです"]


@pytest.fixture
def font(tmp_path, make_font):
    return make_font(tmp_path / "f" / "Test.ttf", CHARS, vertical=True)


def _page(value, shape=(900, 700)):
    return (np.full(shape, value, np.uint8), np.full(shape, BACKGROUND, np.uint8),
            np.zeros(shape, bool))


def _only(style):
    return tuple(1.0 if name == style else 0.0 for name in STYLES)


def _block(font, style, seed=0, **options):
    options = {"vertical": False, "line_spacing": (1.2, 1.2)} | options
    return render_block(["あい", "う"], font, 90, style=style, rng=random.Random(seed), **options)


@pytest.mark.parametrize("style", TITLE_STYLES)
@pytest.mark.parametrize("dark", [True, False])
def test_every_layer_differs_from_the_one_around_it(style, dark):
    for seed in range(60):
        look = choose_look(style, 100, random.Random(seed), dark)
        assert (look.outer_value < 40) == dark and look.outer_px >= 2
        around = look.outer_value
        if look.inner_px:
            assert look.inner_px < look.outer_px
            assert abs(look.inner_value - look.outer_value) >= 60
            around = look.inner_value
        assert all(abs(grey - around) >= 60 for grey in look.fill)
        assert (look.fill[0] != look.fill[1]) == (style in ("split", "gradient"))
        assert style != "split" or abs(look.fill[0] - look.fill[1]) >= 60
        assert (look.shadow != (0, 0)) == (style == "shadow")


def test_an_unknown_title_style_is_refused():
    with pytest.raises(ValueError, match="Not a title style"):
        choose_look("plain", 100, random.Random(0))


@pytest.mark.parametrize("dx,dy", [(4, 4), (-4, 4), (4, -4), (-4, -4)])
def test_the_shadow_is_solid_and_falls_to_the_right_side(dx, dy):
    layer = np.zeros((21, 21), np.float32)
    layer[10, 10] = 1.0
    cast = cast_shadow(layer, (dx, dy))
    for step in range(5):
        assert cast[10 + step * np.sign(dy), 10 + step * np.sign(dx)] == 1.0
    ys, xs = np.nonzero(cast)
    assert sorted({10, 10 + dy}) == [ys.min(), ys.max()]
    assert xs.min() >= min(10, 10 + dx) - 1 and xs.max() <= max(10, 10 + dx) + 1


def test_no_shift_casts_no_shadow_and_a_crooked_one_is_refused():
    layer = np.eye(5, dtype=np.float32)
    assert (cast_shadow(layer, (0, 0)) == layer).all()
    with pytest.raises(ValueError, match="45-degree"):
        cast_shadow(layer, (3, 1))


def test_ramp_fades_or_switches_in_the_middle():
    fade = ramp(100, 20, 80, (200, 80), sharp=False)
    assert fade[0] == fade[20] == 200 and fade[80] == fade[99] == 80
    assert fade[50] == pytest.approx(140) and (np.diff(fade) <= 0).all()
    assert set(ramp(100, 20, 80, (200, 80), sharp=True)) == {200.0, 80.0}
    assert list(np.flatnonzero(np.diff(ramp(100, 20, 80, (200, 80), sharp=True)))) == [49]


@pytest.mark.parametrize("rotation", [0.0, 7.0])
@pytest.mark.parametrize("vertical", [True, False])
@pytest.mark.parametrize("style", TITLE_STYLES)
def test_everything_drawn_is_labelled(font, style, vertical, rotation):
    for seed in range(4):
        block = _block(font, style, seed, vertical=vertical, rotation=rotation)
        gray, mask, _ = _page(128)
        composite(gray, mask, block, 40, 30)
        changed = np.abs(gray.astype(int) - 128) > 70      # a half-covered edge pixel changes less
        assert changed.any() and (mask[changed] == TEXT).all()
        assert (block.stroke >= block.fill - 0.01).all()   # the border holds the letters
        if block.inner is not None:
            assert (block.stroke >= block.inner - 0.01).all()
            assert (block.inner >= block.fill - 0.01).all()


@pytest.mark.parametrize("style", ["split", "gradient"])
def test_two_tones_run_from_the_top_to_the_bottom_of_every_line(font, style):
    block = _block(font, style)
    solid = block.fill > 0.99
    rows = np.flatnonzero(solid.any(axis=1))
    cut = rows[np.flatnonzero(np.diff(rows) > 1)[0]] + 1    # the gap between the two lines
    greys = []
    for line in (slice(0, cut), slice(cut, None)):
        inked = np.flatnonzero(solid[line].any(axis=1))
        tones, ink = block.tones[line], solid[line]
        greys.append([tones[row][ink[row]].mean() for row in (inked[2], inked[-3])])
    assert abs(greys[0][0] - greys[0][1]) > 40
    assert greys[0] == pytest.approx(greys[1], abs=12)      # both lines alike


def test_the_drawn_layers_have_the_chosen_greys(font):
    block = _block(font, "double_rim", dark_outside=True)
    gray, mask, _ = _page(128)
    composite(gray, mask, block, 0, 0)
    h, w = block.stroke.shape
    drawn = gray[:h, :w].astype(int)
    letters = block.fill > 0.99
    rim = (block.inner > 0.99) & (block.fill < 0.01)
    border = (block.stroke > 0.99) & (block.inner < 0.01)
    assert letters.any() and rim.any() and border.any()
    assert (np.abs(drawn[letters] - block.tones[letters]) <= 1).all()
    assert (np.abs(drawn[rim] - block.inner_value) <= 1).all() and block.inner_value > 200
    assert (np.abs(drawn[border] - block.stroke_value) <= 3).all() and block.stroke_value < 40


@pytest.mark.parametrize("style", ["split", "gradient"])
def test_both_tones_reach_the_page(font, style):
    block = _block(font, style)
    gray, mask, _ = _page(128)
    composite(gray, mask, block, 0, 0)
    h, w = block.stroke.shape
    letters = block.fill > 0.99
    drawn = gray[:h, :w].astype(int)[letters]
    assert (np.abs(drawn - block.tones[letters]) <= 1).all()
    assert drawn.max() - drawn.min() > 40


def _fixed_look(monkeypatch, look):
    monkeypatch.setattr(generate, "choose_look", lambda *args: look)


@pytest.mark.parametrize("shadow", [(12, 12), (-12, 12), (12, -12)])
def test_the_shadow_is_drawn_beyond_the_border(font, monkeypatch, shadow):
    look = TitleLook(4, 0, (250, 250), shadow=shadow)
    _fixed_look(monkeypatch, look)
    block = _block(font, "shadow")
    ys, xs = np.nonzero(block.fill > 0.5)
    h, w = block.stroke.shape
    reach = {"left": xs.min(), "right": w - 1 - xs.max(), "up": ys.min(), "down": h - 1 - ys.max()}
    sides = {"right" if shadow[0] > 0 else "left", "down" if shadow[1] > 0 else "up"}
    for side, pixels in reach.items():
        assert pixels == pytest.approx(16 if side in sides else 4, abs=2), side


@pytest.mark.parametrize("inner_px", [0, 3])
def test_letters_that_cross_themselves_have_no_holes(tmp_path, monkeypatch, crossing_font,
                                                     inner_px):
    """The outline of such a glyph has a hole, which would stay unlabelled."""
    _fixed_look(monkeypatch, TitleLook(6, 0, (250, 250), inner_px=inner_px, inner_value=250))
    block = render_block(["あ"], crossing_font(tmp_path / "x.ttf"), 200, vertical=False,
                         style="double_rim", rng=random.Random(0))
    assert (block.stroke >= block.fill).all()
    if inner_px:
        assert (block.inner >= block.fill).all() and (block.stroke >= block.inner).all()


def test_the_tones_turn_with_the_letters(font, monkeypatch):
    _fixed_look(monkeypatch, TitleLook(4, 0, (250, 100), sharp=True))
    block = render_block(["あいうえおか"], font, 60, vertical=False, style="split",
                         rng=random.Random(0), rotation=20)
    solid = block.fill > 0.99
    middles = []
    for part in np.array_split(np.arange(solid.shape[1]), 6):
        light = np.nonzero(solid[:, part] & (block.tones[:, part] > 200))[0]
        dark = np.nonzero(solid[:, part] & (block.tones[:, part] < 150))[0]
        assert light.mean() < dark.mean()                  # light on top, along the whole line
        middles.append((light.mean() + dark.mean()) / 2)
    assert middles[0] - middles[-1] > 60                   # the line climbs, and the tones with it


def test_vertical_lines_split_across_or_down_the_column(font, monkeypatch):
    _fixed_look(monkeypatch, TitleLook(4, 0, (250, 100), sharp=True))
    kinds = set()
    for seed in range(12):
        block = render_block(["っーっ"], font, 90, vertical=True, style="split",
                             rng=random.Random(seed))
        solid = block.fill > 0.99
        light = np.argwhere(solid & (block.tones > 200)).mean(axis=0)
        dark = np.argwhere(solid & (block.tones < 150)).mean(axis=0)
        down, across = dark - light
        kinds.add("down" if down > across else "across")
        assert max(down, across) > 20 and abs(min(down, across)) < 20
    assert kinds == {"down", "across"}


def test_a_shadow_of_a_thin_slanted_line_has_no_pinholes():
    layer = np.eye(30, dtype=np.float32)[:, ::-1].copy()
    cast = cast_shadow(np.pad(layer, 10), (6, 6))
    closed = cv2.morphologyEx(cast, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    middle = (slice(16, 36), slice(16, 36))
    assert cast[middle].any() and (cast[middle] == closed[middle]).all()


def test_the_inner_rim_is_not_judged_against_the_art(font):
    block = _block(font, "double_rim", dark_outside=True)
    ink, _ = generate._visible_ink(np.full(block.stroke.shape, 250, np.uint8), block, 2.0,
                                   SyntheticConfig())
    assert ink.any() and not ink[block.inner > 0.5].any()


@pytest.mark.parametrize("style", TITLE_STYLES)
def test_only_the_outer_border_must_stand_out_from_the_art(font, style):
    config = SyntheticConfig()
    for seed in range(6):
        dark = _block(font, style, seed, dark_outside=True)
        light = _block(font, style, seed, dark_outside=False)
        white, black = (np.full(dark.stroke.shape, v, np.uint8) for v in (250, 5))
        assert is_readable(white, dark, 90, 9, config)
        assert not is_readable(black, dark, 90, 9, config)
        assert is_readable(np.full(light.stroke.shape, 5, np.uint8), light, 90, 9, config)


@pytest.mark.parametrize("style", TITLE_STYLES)
@pytest.mark.parametrize("page_value", [5, 250])
def test_lettering_keeps_its_style_and_picks_the_border_that_shows(font, monkeypatch, style,
                                                                   page_value):
    drawn = []

    def spy(*args, **kwargs):
        block = render_block(*args, **kwargs)
        drawn.append((kwargs["style"], block))
        return block

    monkeypatch.setattr(generate, "render_block", spy)
    config = SyntheticConfig(lettering_style_weights=_only(style), lettering_font_px=(72, 90))
    for seed in range(8):
        gray, mask, occupied = _page(page_value)
        placed = place_lettering(gray, mask, occupied, CORPUS, [font], random.Random(seed), config)
        assert placed
        assert abs(drawn[-1][1].stroke_value - page_value) > 180
    assert {name for name, _ in drawn} == {style}
    assert len(drawn) > 8          # some started with the border that doesn't show


def test_lettering_uses_the_title_styles_by_default():
    weights = dict(zip(STYLES, SyntheticConfig().lettering_style_weights, strict=True))
    assert all(weights[style] > 0 for style in TITLE_STYLES)
    assert len(SyntheticConfig().style_weights) == 4        # ordinary blocks never do


@pytest.mark.parametrize("font_px,expected", [(20, "outlined"), (60, "shadow")])
def test_small_ordinary_blocks_are_outlined_instead(font, tmp_path, monkeypatch, font_px, expected):
    gray, mask, _ = _page(20)
    write_image(tmp_path / "p.png", gray)
    write_image(tmp_path / "m.png", mask)
    record = PageRecord(id="p", image="p.png", mask="m.png", source="manga109", width=700,
                        height=900, boxes=[], texts=[], box_status=[], book="b", index=0, side="L")
    styles = []
    monkeypatch.setattr(generate, "render_block", lambda *a, **k: (
        styles.append(k["style"]), render_block(*a, **k))[1])
    config = SyntheticConfig(style_weights=_only("shadow"), font_px=(font_px, font_px),
                             blocks=(3, 3))
    make_synthetic_page(record, tmp_path, CORPUS, [font], random.Random(0), config)
    assert set(styles) == {expected}


def test_cli_accepts_the_title_styles():
    weights = dict(zip(STYLES, fill_weights(["split=0.2", "shadow=0.1"]), strict=True))
    assert (weights["split"], weights["shadow"], weights["gradient"]) == (0.2, 0.1, 0.0)
