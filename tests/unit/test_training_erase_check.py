"""Unit tests: the erase check (ink left / art erased by the app's erase step) (D10)."""

from __future__ import annotations

import numpy as np
import pytest

from training.detection.dataset.automask import BACKGROUND, IGNORE, TEXT
from training.detection.evaluate.erase_check import GROW_PX, LABEL_PAD, page_counts, summarize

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
    assert counts == {"ink": 300, "left_outside": 0, "left_inside": 0, "stray": 0,
                      "pred": 1, "true": 1, "hits": 1}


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
    pages = [{"ink": 100, "left_outside": 3, "left_inside": 1, "stray": 50, "pred": 4,
              "true": 5, "hits": 3},
             {"ink": 100, "left_outside": 0, "left_inside": 0, "stray": 150, "pred": 2,
              "true": 1, "hits": 1}]
    assert summarize(pages) == {"pages": 2, "ink_left_pct": 2.0, "left_outside_box_pct": 1.5,
                                "left_inside_box_pct": 0.5, "stray_px_per_page": 100.0,
                                "boxes": 6, "box_precision": round(4 / 6, 4),
                                "box_recall": round(4 / 6, 4)}
