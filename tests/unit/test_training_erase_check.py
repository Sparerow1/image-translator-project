"""Unit tests: the erase check (ink left / art erased by the app's erase step) (D10)."""

from __future__ import annotations

import numpy as np
import pytest

from training.detection.dataset.automask import BACKGROUND, IGNORE, TEXT
from training.detection.evaluate import erase_check
from training.detection.evaluate.erase_check import (
    GROW_PX,
    LABEL_PAD,
    OFF,
    Rule,
    fill_partial_masks,
    page_counts,
    page_counts_for_rules,
    rules_for,
    summarize,
)

LABEL = np.array([[20, 20, 40, 60]], np.float32)


def _page():
    """A 100x120 page with one labelled block of dark ink (rows 25-54, cols 25-34)."""
    gray = np.full((120, 100), 250, np.uint8)
    truth = np.full((120, 100), BACKGROUND, np.uint8)
    gray[25:55, 25:35] = 10
    truth[25:55, 25:35] = TEXT
    return gray, truth


def _mask(*areas):
    mask = np.zeros((120, 100), np.uint8)
    for x0, y0, x1, y1 in areas:
        mask[y0:y1, x0:x1] = 1
    return mask


def test_a_found_block_leaves_no_ink_and_erases_no_art():
    gray, truth = _page()
    counts = page_counts(gray, truth, LABEL, LABEL, _mask((25, 25, 35, 55)))
    assert counts == {"ink": 300, "left_outside": 0, "left_inside": 0,
                      "text": 300, "text_left_outside": 0, "text_left_inside": 0,
                      "stray": 0, "pred": 1, "true": 1, "hits": 1}


def test_ink_of_a_block_with_no_box_is_left_outside_boxes():
    gray, truth = _page()
    counts = page_counts(gray, truth, LABEL, np.zeros((0, 4)), _mask((25, 25, 35, 55)))
    assert counts["left_outside"] == counts["ink"] == 300
    assert counts["left_inside"] == counts["stray"] == counts["hits"] == 0


def test_ink_the_mask_misses_inside_a_box_is_left_inside():
    gray, truth = _page()
    # mask covers rows 25-29 only: ink rows 36-54 (more than 6 px below) stay
    counts = page_counts(gray, truth, LABEL, LABEL, _mask((25, 25, 35, 30)))
    assert counts["left_outside"] == 0
    assert counts["left_inside"] == 190


def test_growth_and_label_padding_match_the_det_v2_comparison():
    # The det-v1/det-v2/CTD numbers in docs/PROGRESS.md were measured with these.
    assert (GROW_PX, LABEL_PAD) == (6, 4)


def test_erasing_7_px_or_more_from_any_label_is_stray():
    gray, truth = _page()
    # Columns 41-47 sit 7-13 px right of the ink (last ink column 34), outside
    # the labelled box (columns 20-39): all 7 x 10 erased pixels are stray.
    box = np.array([[41, 30, 48, 40]], np.float32)
    counts = page_counts(gray, truth, LABEL, box, _mask((41, 30, 48, 40)))
    assert counts["stray"] == 70


def test_erasing_inside_a_labelled_box_is_never_stray():
    gray, truth = _page()
    empty_label = np.array([[60, 10, 95, 50]], np.float32)     # a label with no ink
    labels = np.vstack([LABEL, empty_label])
    counts = page_counts(gray, truth, labels, empty_label, _mask((65, 15, 90, 45)))
    assert counts["stray"] == 0


def test_light_text_does_not_count_as_ink():
    gray, truth = _page()
    gray[25:55, 25:35] = 200
    assert page_counts(gray, truth, LABEL, LABEL, _mask())["ink"] == 0


def test_light_text_left_behind_counts_as_text_left_only():
    gray, truth = _page()
    gray[25:55, 25:30] = 255                  # left half of the letters is white
    missed = page_counts(gray, truth, LABEL, np.zeros((0, 4)), _mask())
    assert (missed["ink"], missed["left_outside"]) == (150, 150)
    assert (missed["text"], missed["text_left_outside"], missed["text_left_inside"]) \
        == (300, 300, 0)
    # The mask finds rows 25-29 only: rows 36-54 stay, white and dark alike.
    partial = page_counts(gray, truth, LABEL, LABEL, _mask((25, 25, 35, 30)))
    assert (partial["left_inside"], partial["text_left_inside"]) == (95, 190)
    assert partial["text_left_outside"] == 0


def test_unsure_pixels_and_paint_outside_labels_are_not_text():
    gray, truth = _page()
    truth[25:30, 25:35] = IGNORE              # 5 of the 30 letter rows
    truth[90:95, 70:80] = TEXT                # paint with no labelled box
    assert page_counts(gray, truth, LABEL, LABEL, _mask())["text"] == 250


def test_letters_just_past_a_labelled_box_still_count():
    gray, truth = _page()
    gray[25:55, 41:48] = 10                   # the label ends at column 40, padded to 43
    truth[25:55, 41:48] = TEXT
    counts = page_counts(gray, truth, LABEL, LABEL, _mask())
    assert counts["text"] == counts["ink"] == 300 + 3 * 30


def test_a_box_on_art_with_no_mask_ink_is_erased_whole_as_stray():
    gray, truth = _page()
    art_box = np.array([[60, 80, 90, 100]], np.float32)       # far from any label
    counts = page_counts(gray, truth, LABEL, np.vstack([LABEL, art_box]),
                         _mask((25, 25, 35, 55)))
    assert counts["stray"] == pytest.approx(31 * 21, abs=31 + 21)   # whole box (+ edges)
    assert counts["pred"] == 2 and counts["hits"] == 1


def test_erasing_next_to_unsure_labels_is_not_stray():
    gray, truth = _page()
    truth[80:100, 60:90] = IGNORE                              # "don't know" area
    counts = page_counts(gray, truth, LABEL, np.array([[60, 80, 90, 100]], np.float32),
                         _mask((60, 80, 90, 100)))
    assert counts["stray"] == 0


def test_summarize_reports_percentages_and_per_page_stray():
    pages = [{"ink": 100, "left_outside": 3, "left_inside": 1, "text": 300,
              "text_left_outside": 30, "text_left_inside": 6, "stray": 50, "pred": 4,
              "true": 5, "hits": 3},
             {"ink": 100, "left_outside": 0, "left_inside": 0, "text": 100,
              "text_left_outside": 0, "text_left_inside": 4, "stray": 150, "pred": 2,
              "true": 1, "hits": 1}]
    assert summarize(pages) == {"pages": 2, "ink_left_pct": 2.0, "left_outside_box_pct": 1.5,
                                "left_inside_box_pct": 0.5, "text_left_pct": 10.0,
                                "text_left_outside_box_pct": 7.5,
                                "text_left_inside_box_pct": 2.5, "stray_px_per_page": 100.0,
                                "boxes": 6, "box_precision": round(4 / 6, 4),
                                "box_recall": round(4 / 6, 4)}


# --- Partial-mask rule ---------------------------------------------------

# The mask covers ink rows 25-29 only; within NEAR_PX (2) of it lie rows
# 25-31: 7 of 30 ink rows, a 23 % share of the box's dark pixels.
TOP_ONLY = (25, 25, 35, 30)


def test_rule_fills_the_dark_pixels_of_a_box_the_mask_barely_covers():
    gray, _ = _page()
    out = fill_partial_masks(gray, LABEL, _mask(TOP_ONLY), Rule(ratio=0.5))
    assert out.dtype == np.uint8 and set(np.unique(out)) == {0, 1}
    assert np.array_equal(out > 0, gray <= 170)         # all the ink, nothing else


def test_rule_keeps_the_mask_when_it_covers_enough():
    gray, _ = _page()
    mask = _mask(TOP_ONLY)
    assert np.array_equal(fill_partial_masks(gray, LABEL, mask, Rule(ratio=0.2)), mask)


def test_rule_off_returns_the_mask_as_0_1():
    gray, _ = _page()
    mask = _mask(TOP_ONLY) * 255
    assert np.array_equal(fill_partial_masks(gray, LABEL, mask, OFF), mask // 255)


def test_rule_leaves_boxes_the_app_erases_whole():
    # 4 mask pixels < MIN_MASK_PIXELS (8): the app erases this box whole anyway.
    gray, _ = _page()
    mask = _mask((25, 25, 27, 27))
    assert np.array_equal(fill_partial_masks(gray, LABEL, mask, Rule(ratio=0.9)), mask)


def test_rule_uses_the_dark_level_and_ignores_pixels_outside_boxes():
    gray, _ = _page()
    gray[25:55, 30:35] = 150                  # right half of the ink: mid grey
    gray[100:110, 60:70] = 10                 # dark art outside every box
    out = fill_partial_masks(gray, LABEL, _mask(TOP_ONLY), Rule(ratio=0.5, dark_level=100))
    assert out[40, 27] == 1 and out[40, 32] == 0   # dark filled, grey not
    assert out[100:110, 60:70].sum() == 0


def test_rule_judges_each_box_on_the_original_mask():
    # Two overlapping boxes: the first one's fill must not make the second
    # look covered, so the result is the same in either order.
    gray, _ = _page()
    boxes = np.array([[20, 20, 40, 60], [22, 22, 38, 58]], np.float32)
    mask = _mask(TOP_ONLY)
    forward = fill_partial_masks(gray, boxes, mask, Rule(ratio=0.5))
    backward = fill_partial_masks(gray, boxes[::-1], mask, Rule(ratio=0.5))
    assert np.array_equal(forward, backward)


def test_rule_removes_ink_left_inside_a_box():
    gray, truth = _page()
    off, rule = page_counts_for_rules(gray, truth, LABEL, LABEL, _mask(TOP_ONLY),
                                      [OFF, Rule(ratio=0.5)])
    assert off == page_counts(gray, truth, LABEL, LABEL, _mask(TOP_ONLY))
    assert off["left_inside"] == 190 and rule["left_inside"] == 0
    assert rule["stray"] == off["stray"] == 0
    assert {k: rule[k] for k in ("ink", "pred", "true", "hits")} == \
        {k: off[k] for k in ("ink", "pred", "true", "hits")}


def test_rule_erasing_dark_art_in_a_predicted_box_is_stray():
    gray, truth = _page()
    gray[80:100, 60:90] = 10                  # dark drawing, no label
    art_box = np.array([[58, 78, 92, 102]], np.float32)
    mask = _mask((25, 25, 35, 55), (60, 80, 64, 84))      # mask catches a corner of it
    off, rule = page_counts_for_rules(gray, truth, LABEL, np.vstack([LABEL, art_box]),
                                      mask, [OFF, Rule(ratio=0.5)])
    assert off["stray"] == 16                 # just the 4x4 mask corner
    assert rule["stray"] == 30 * 20           # the whole drawing


def test_rules_for_builds_the_grid_with_one_off():
    assert rules_for([0.0, 0.3, 0.5], [120, 170]) == [
        OFF, Rule(0.3, 120), Rule(0.3, 170), Rule(0.5, 120), Rule(0.5, 170)]
    assert rules_for([0.5, 0.0, 0.0], [170]) == [Rule(0.5, 170), OFF]
    assert rules_for([], [170]) == [OFF]
    assert [r.name for r in rules_for([0, 0.35], [170])] == ["off", "ratio0.35-dark170"]


# --- CTD as the detector -----------------------------------------------------

class _FakeCTD:
    def __init__(self):
        self.images = []

    def detect_with_mask(self, image):
        from image_translator.models.geometry import BBox
        from image_translator.models.regions import TextRegion

        self.images.append(image)
        regions = [TextRegion(id=0, bbox=BBox(10, 20, 30, 40), confidence=0.4),
                   TextRegion(id=1, bbox=BBox(50, 60, 5, 5), confidence=0.9)]
        return regions, np.full((image.height, image.width), 255, np.uint8)


def test_ctd_predictor_gives_corner_boxes_most_confident_first(monkeypatch):
    fake = _FakeCTD()
    monkeypatch.setattr(erase_check, "make_ctd", lambda: fake)
    boxes, mask = erase_check.ctd_predictor()(np.zeros((120, 100), np.uint8))
    assert boxes.tolist() == [[50, 60, 55, 65], [10, 20, 40, 60]]
    assert mask.shape == (120, 100)
    assert fake.images[0].mode == "RGB" and fake.images[0].size == (100, 120)
