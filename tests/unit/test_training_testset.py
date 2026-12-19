"""Unit tests: hand-checked test-set helpers (D10)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from conftest import draw_letters

from training.detection.automask import TEXT
from training.detection.export import PageRecord, write_image
from training.detection.manga109 import Box
from training.detection.testset import (
    BoxFix,
    PageReview,
    ReviewStatus,
    TestSet,
    apply_box_fix,
    local_threshold_mask,
    select_pages,
)


def _record(book, index, boxes=1):
    return PageRecord(id=f"{book}__{index:03d}_R", image="", mask="", source="manga109",
                      width=100, height=100, boxes=[[0, 0, 10, 10]] * boxes,
                      book=book, index=index, side="R")


def test_select_pages_takes_turns_between_books_and_skips_empty_pages():
    records = [_record("Long", i) for i in range(20)] + [_record("Short", i) for i in range(2)]
    records.append(_record("Short", 99, boxes=0))
    chosen = select_pages(records, count=4, seed=0)
    books = [r.book for r in chosen]
    assert books.count("Short") == 2 and books.count("Long") == 2
    assert all(r.boxes for r in chosen)


def test_select_pages_is_deterministic_and_capped():
    records = [_record(f"B{b}", i) for b in range(3) for i in range(5)]
    assert select_pages(records, 6, seed=3) == select_pages(records, 6, seed=3)
    assert len(select_pages(records, 100)) == 15


def _test_set(tmp_path, gray, box):
    root = tmp_path / "testset"
    record = PageRecord(id="P", image="images/P.jpg", mask="masks/P.png", source="manga109",
                        width=gray.shape[1], height=gray.shape[0], boxes=[box.as_list()],
                        box_status=["fail"], book="B", index=0, side="R")
    write_image(root / "images" / "P.jpg", gray)
    write_image(root / "masks" / "P.png", np.zeros_like(gray))
    test_set = TestSet(root, [record], {"P": PageReview(flagged=[0])})
    test_set.save()
    return test_set


def test_test_set_save_load_round_trip(tmp_path):
    test_set = _test_set(tmp_path, np.full((50, 50), 250, np.uint8), Box(5, 5, 40, 40))
    loaded = TestSet.load(test_set.root)
    assert loaded.records == test_set.records
    assert loaded.reviews == test_set.reviews
    assert loaded.counts() == {"draft": 1, "checked": 0, "approved": 0}


def test_apply_box_fix_invert_finds_light_letters(tmp_path):
    gray = np.full((120, 120), 250, np.uint8)
    box = Box(20, 20, 80, 100)
    gray[box.y0:box.y1, box.x0:box.x1] = 10
    draw_letters(gray, (box.x0, box.y0, box.x1, box.y1), value=245)
    test_set = _test_set(tmp_path, gray, box)
    apply_box_fix(test_set, "P", 0, BoxFix.INVERT)
    mask = cv2.imread(str(test_set.mask_path("P")), cv2.IMREAD_GRAYSCALE)
    light = gray > 128
    inside = (slice(box.y0, box.y1), slice(box.x0, box.x1))
    assert (mask[inside][light[inside]] == TEXT).mean() > 0.9
    assert test_set.reviews["P"].flagged == []
    assert test_set.reviews["P"].status is ReviewStatus.CHECKED


def test_apply_box_fix_manual_keeps_flag_and_draft_status(tmp_path):
    test_set = _test_set(tmp_path, np.full((50, 50), 250, np.uint8), Box(5, 5, 40, 40))
    apply_box_fix(test_set, "P", 0, BoxFix.MANUAL)
    assert test_set.reviews["P"].flagged == [0]
    assert test_set.reviews["P"].status is ReviewStatus.DRAFT


def test_apply_box_fix_accept_keeps_mask_and_clears_flag(tmp_path):
    test_set = _test_set(tmp_path, np.full((50, 50), 250, np.uint8), Box(5, 5, 40, 40))
    before = test_set.mask_path("P").read_bytes()
    apply_box_fix(test_set, "P", 0, BoxFix.ACCEPT)
    assert test_set.mask_path("P").read_bytes() == before
    assert test_set.reviews["P"].status is ReviewStatus.CHECKED


def test_local_threshold_finds_letters_on_a_gradient():
    gray = np.tile(np.linspace(140, 250, 120).astype(np.uint8), (120, 1))
    box = Box(10, 10, 110, 110)
    draw_letters(gray, (box.x0, box.y0, box.x1, box.y1), value=0)
    mask = local_threshold_mask(gray, box)
    letters = gray < 60
    assert (mask[letters] == TEXT).mean() > 0.9
    assert (mask[~letters & (mask > 0)]).size < letters.sum()  # mostly letters only
    assert not mask[:10].any() and not mask[110:].any()


def test_review_status_values_are_stable():
    # review.json stores these strings; renaming them would break saved work.
    assert [s.value for s in ReviewStatus] == ["draft", "checked", "approved"]
    with pytest.raises(ValueError):
        ReviewStatus("done")
