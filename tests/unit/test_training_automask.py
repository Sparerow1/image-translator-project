"""Unit tests: automatic letter masks from Manga109 boxes (D10)."""

from __future__ import annotations

import cv2
import numpy as np
from conftest import draw_letters

from training.detection.dataset.automask import (
    BACKGROUND,
    IGNORE,
    TEXT,
    AutoMaskConfig,
    MaskStatus,
    box_mask,
    page_mask,
)
from training.detection.dataset.manga109 import Box

BOX = Box(60, 40, 120, 140)


def _page(fill=250):
    return np.full((200, 200), fill, np.uint8)


def _box_values(page_mask_array, box=BOX):
    return page_mask_array[box.y0:box.y1, box.x0:box.x1]


def test_plain_letters_pass_and_mask_only_the_ink():
    gray = _page()
    draw_letters(gray, (BOX.x0, BOX.y0, BOX.x1, BOX.y1))
    mask, (result,) = page_mask(gray, [BOX])
    assert result.status is MaskStatus.PASS and not result.inverted
    inside = _box_values(mask)
    ink = _box_values(gray) < 128
    assert (inside[ink] == TEXT).all()
    assert (inside[~ink] == BACKGROUND).mean() > 0.95


def test_letter_touching_the_box_edge_is_kept():
    # Regression: the first rule dropped every shape touching the box edge,
    # which removed real letters (Manga109 boxes are drawn tightly).
    gray = _page()
    draw_letters(gray, (BOX.x0, BOX.y0, BOX.x1, BOX.y1))
    cv2.line(gray, (BOX.x0, BOX.y0 + 10), (BOX.x0 + 15, BOX.y0 + 10), 0, 2)
    mask, (result,) = page_mask(gray, [BOX])
    assert result.status is MaskStatus.PASS
    assert mask[BOX.y0 + 10, BOX.x0 + 1] == TEXT


def test_bubble_border_continuing_outside_the_box_is_dropped():
    # Regression: dropped borders used to be counted as paper, which made
    # plain bubbles fail the "even paper" check.
    gray = _page()
    draw_letters(gray, (BOX.x0, BOX.y0, BOX.x1, BOX.y1))
    cv2.line(gray, (BOX.x1 - 2, 0), (BOX.x1 - 2, 199), 0, 2)  # crosses the whole box
    mask, (result,) = page_mask(gray, [BOX])
    assert result.status is MaskStatus.PASS
    assert (mask[:, BOX.x1 - 2] != TEXT).all()


def test_blurred_scan_like_letters_still_pass():
    gray = _page()
    draw_letters(gray, (BOX.x0, BOX.y0, BOX.x1, BOX.y1))
    gray = cv2.GaussianBlur(gray, (0, 0), 1.0)
    _, (result,) = page_mask(gray, [BOX])
    assert result.status is MaskStatus.PASS


def test_a_few_dots_such_as_an_ellipsis_still_pass():
    gray = _page()
    draw_letters(gray, (BOX.x0, BOX.y0, BOX.x1, BOX.y1), rows=2)
    for y in range(BOX.y0 + 70, BOX.y0 + 95, 6):
        gray[y:y + 2, BOX.x0 + 30:BOX.x0 + 32] = 0
    _, (result,) = page_mask(gray, [BOX])
    assert result.status is MaskStatus.PASS


def test_light_letters_on_black_pass_as_inverted():
    gray = _page()
    gray[BOX.y0:BOX.y1, BOX.x0:BOX.x1] = 10
    draw_letters(gray, (BOX.x0, BOX.y0, BOX.x1, BOX.y1), value=245)
    mask, (result,) = page_mask(gray, [BOX])
    assert result.status is MaskStatus.PASS and result.inverted
    assert (_box_values(mask)[_box_values(gray) > 128] == TEXT).all()


def test_letters_on_screentone_fail_and_become_ignore():
    gray = _page()
    gray[BOX.y0:BOX.y1:3, BOX.x0:BOX.x1:3] = 60
    draw_letters(gray, (BOX.x0, BOX.y0, BOX.x1, BOX.y1))
    mask, (result,) = page_mask(gray, [BOX])
    assert result.status is MaskStatus.FAIL
    assert (_box_values(mask) == IGNORE).all()


def test_art_crossing_the_box_fails():
    gray = _page()
    draw_letters(gray, (BOX.x0, BOX.y0, BOX.x1, BOX.y1))
    for x in range(0, 200, 6):  # hatching that runs through the box
        cv2.line(gray, (x, 0), (x + 40, 199), 0, 2)
    _, (result,) = page_mask(gray, [BOX])
    assert result.status is MaskStatus.FAIL


def test_too_small_box_fails():
    gray = _page()
    result = box_mask(gray, Box(10, 10, 15, 15))
    assert result.status is MaskStatus.FAIL and result.reason == "box too small"


def test_keep_failed_writes_the_draft_instead_of_ignore():
    gray = _page()
    gray[BOX.y0:BOX.y1:3, BOX.x0:BOX.x1:3] = 60
    draw_letters(gray, (BOX.x0, BOX.y0, BOX.x1, BOX.y1))
    mask, (result,) = page_mask(gray, [BOX], keep_failed=True)
    assert result.status is MaskStatus.FAIL
    assert IGNORE not in _box_values(mask)
    assert (_box_values(mask) == TEXT).any()


def test_text_wins_over_ignore_and_ignore_regions_are_written():
    gray = _page()
    draw_letters(gray, (BOX.x0, BOX.y0, BOX.x1, BOX.y1))
    sliver = Box(0, 0, 20, 20)
    mask, _ = page_mask(gray, [BOX], ignore=[sliver, BOX])
    assert (mask[0:20, 0:20] == IGNORE).all()
    assert (_box_values(mask) == TEXT).any()


def test_config_thresholds_are_respected():
    gray = _page(fill=200)  # grey paper
    draw_letters(gray, (BOX.x0, BOX.y0, BOX.x1, BOX.y1))
    assert box_mask(gray, BOX).status is MaskStatus.FAIL
    relaxed = AutoMaskConfig(paper_min_mean=150)
    assert box_mask(gray, BOX, relaxed).status is MaskStatus.PASS


def test_polarity_letters_takes_the_polarity_asked_for_without_a_quality_check():
    from training.detection.dataset.automask import polarity_letters

    gray = np.full((60, 80), 240, np.uint8)
    cv2.rectangle(gray, (20, 20), (30, 40), 20, -1)    # one dark letter stroke
    box = Box(10, 10, 70, 50)
    region, dark = polarity_letters(gray, box, inverted=False)
    _, light = polarity_letters(gray, box, inverted=True)
    assert region == Box(0, 0, 80, 60)                 # grown by pad_px, clipped
    assert dark[20:41, 20:31].all() and dark.sum() == 11 * 21
    assert not light[20:41, 20:31].any()               # the paper is dropped as a border
    tiny = Box(10, 10, 12, 12)
    assert not polarity_letters(gray, tiny, inverted=False)[1].any()
