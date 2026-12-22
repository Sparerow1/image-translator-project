"""Unit tests: hand-checked test-set helpers (D10)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from conftest import draw_letters

from training.detection.dataset.automask import (
    BACKGROUND,
    IGNORE,
    TEXT,
    AutoMaskConfig,
    page_mask,
)
from training.detection.dataset.export import PageRecord, write_image
from training.detection.dataset.manga109 import Box
from training.detection.testset.core import (
    MANUAL_STATUS,
    BoxFix,
    FillMethod,
    PageReview,
    ReviewStatus,
    TestSet,
    add_box,
    apply_box_fix,
    box_at,
    clear_box,
    fill_box,
    local_threshold_mask,
    remove_box,
    remove_tone,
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


def test_redo_removes_draft_letters_outside_the_box_but_keeps_neighbours(tmp_path):
    # Regression (QA): INVERT/LOCAL used to replace only the pixels inside the
    # box, leaving the old draft's letters that stuck out of it.
    gray = np.full((120, 160), 250, np.uint8)
    box = Box(20, 20, 70, 100)
    neighbour = Box(74, 20, 120, 100)
    draw_letters(gray, (box.x0, box.y0, box.x1, box.y1))
    draw_letters(gray, (neighbour.x0, neighbour.y0, neighbour.x1, neighbour.y1))
    cv2.line(gray, (30, 17), (30, 30), 0, 2)  # letter stroke sticking 3 px out of the box
    test_set = _test_set(tmp_path, gray, box)
    test_set.records[0].boxes.append(neighbour.as_list())
    draft, _ = page_mask(gray, [box, neighbour], keep_failed=True)
    write_image(test_set.mask_path("P"), draft)
    assert (draft[15:20, 29:32] == TEXT).any()

    apply_box_fix(test_set, "P", 0, BoxFix.LOCAL)
    mask = cv2.imread(str(test_set.mask_path("P")), cv2.IMREAD_GRAYSCALE)
    assert not (mask[15:20, 29:32] == TEXT).any()  # stale draft outside the box is gone
    inside_neighbour = (slice(neighbour.y0, neighbour.y1), slice(neighbour.x0, neighbour.x1))
    assert np.array_equal(mask[inside_neighbour], draft[inside_neighbour])


def test_build_test_set_keeps_letters_that_reach_into_a_gutter_sliver(tmp_path):
    # Regression (QA): sliver pixels were reset to IGNORE after the draft,
    # wiping letters of a kept box that stick a few pixels into the sliver.
    from training.detection.dataset.export import PageRecord as Record
    from training.detection.testset.core import build_test_set

    split = tmp_path / "export" / "manga109" / "test"
    gray = np.full((120, 120), 250, np.uint8)
    box = Box(16, 20, 60, 100)
    draw_letters(gray, (box.x0, box.y0, box.x1, box.y1))
    cv2.line(gray, (12, 40), (24, 40), 0, 2)  # stroke reaching 4 px left of the box
    exported = np.zeros_like(gray)
    exported[0:120, 0:15] = 128  # gutter sliver of a box cut by the spread split
    write_image(split / "images" / "P.jpg", gray)
    write_image(split / "masks" / "P.png", exported)
    record = Record(id="P", image="images/P.jpg", mask="masks/P.png", source="manga109",
                    width=120, height=120, boxes=[box.as_list()], texts=["t"],
                    box_status=["pass"], book="B", index=0, side="R")
    (split / "labels.jsonl").write_text(record.to_json() + "\n", encoding="utf-8")
    test_set = build_test_set(tmp_path / "export", count=1)
    mask = cv2.imread(str(test_set.mask_path("P")), cv2.IMREAD_GRAYSCALE)
    assert (mask[39:42, 12:15] == TEXT).any()
    assert (mask[100:120, 0:15] == 128).all()  # the rest of the sliver stays ignore


def _toned_page():
    """A page whose box has letters with a white halo on a dot screentone.

    Returns the page, the box, a draft mask that marked every dark pixel in the
    box (letters and dots) as text, and the letter pixels.
    """
    gray = np.full((160, 160), 250, np.uint8)
    box = Box(20, 20, 140, 140)
    tone = gray[box.y0:box.y1, box.x0:box.x1]
    tone[::4, ::4] = 40
    tone[1::4, ::4] = 40
    tone[::4, 1::4] = 40
    tone[1::4, 1::4] = 40
    letters_box = (40, 40, 120, 120)
    probe = np.full_like(gray, 250)
    draw_letters(probe, letters_box, value=0)
    letters = probe < 128
    halo = cv2.dilate(letters.astype(np.uint8), np.ones((7, 7), np.uint8)) == 1
    gray[halo] = 250
    gray[letters] = 0
    mask = np.zeros_like(gray)
    inside = np.zeros_like(letters)
    inside[box.y0:box.y1, box.x0:box.x1] = True
    mask[(gray < 128) & inside] = TEXT
    return gray, box, mask, letters


def test_remove_tone_drops_dots_and_keeps_haloed_letters():
    gray, box, mask, letters = _toned_page()
    cleaned = remove_tone(gray, mask, box)
    dots = (mask == TEXT) & ~letters
    assert (cleaned[letters] == TEXT).mean() > 0.95
    assert (cleaned[dots] == TEXT).mean() < 0.1
    assert not ((cleaned == TEXT) & (mask != TEXT)).any()  # only ever clears


def test_remove_tone_keeps_small_letter_parts_inside_the_halo():
    gray, box, mask, _ = _toned_page()
    gray[60:80, 128:136] = 250  # a halo patch with an ellipsis dot in it
    gray[69:72, 131:134] = 0
    mask[60:80, 128:136] = 0
    mask[69:72, 131:134] = TEXT
    cleaned = remove_tone(gray, mask, box)
    assert (cleaned[69:72, 131:134] == TEXT).all()


def test_remove_tone_keeps_a_bold_letter_next_to_thin_ones():
    # Regression: a thickness rule for "solid blobs" removed bold kanji (and
    # 信 on a real page) in boxes whose other letters are thin.
    gray, box, mask, letters = _toned_page()
    bold = np.zeros_like(letters)
    bold[118:136, 24:44] = True  # a heavy character, much thicker than the rest
    gray[cv2.dilate(bold.astype(np.uint8), np.ones((7, 7), np.uint8)) == 1] = 250
    gray[bold] = 0
    mask[bold] = TEXT
    cleaned = remove_tone(gray, mask, box)
    assert (cleaned[bold] == TEXT).all()
    assert (cleaned[letters] == TEXT).mean() > 0.95


def test_remove_tone_only_removes_shapes_smaller_than_tiny_px():
    gray, box, mask, _ = _toned_page()
    cleaned = remove_tone(gray, mask, box)
    removed = ((mask == TEXT) & (cleaned != TEXT)).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(removed, connectivity=8)
    assert (stats[1:, cv2.CC_STAT_AREA] < 12).all()


def test_remove_tone_leaves_other_boxes_and_far_pixels_alone():
    gray, box, mask, _ = _toned_page()
    other = Box(20, 20, 40, 40)  # overlaps the toned corner of the box
    mask[150:155, 150:155] = TEXT  # outside the padded box
    cleaned = remove_tone(gray, mask, box, [other])
    region = (slice(other.y0, other.y1), slice(other.x0, other.x1))
    assert np.array_equal(cleaned[region], mask[region])
    assert (cleaned[150:155, 150:155] == TEXT).all()


def test_remove_tone_on_an_empty_box_changes_nothing():
    gray = np.full((50, 50), 250, np.uint8)
    mask = np.zeros_like(gray)
    assert np.array_equal(remove_tone(gray, mask, Box(5, 5, 40, 40)), mask)


def test_apply_box_fix_tone_cleans_the_saved_mask_and_clears_flag(tmp_path):
    gray, box, mask, letters = _toned_page()
    test_set = _test_set(tmp_path, gray, box)
    write_image(test_set.mask_path("P"), mask)
    apply_box_fix(test_set, "P", 0, BoxFix.TONE)
    saved = cv2.imread(str(test_set.mask_path("P")), cv2.IMREAD_GRAYSCALE)
    dots = (mask == TEXT) & ~letters
    assert (saved[dots] == TEXT).mean() < 0.1
    assert (saved[letters] == TEXT).mean() > 0.9  # JPEG page, PNG mask
    assert test_set.reviews["P"].flagged == []


def test_reopen_sends_an_approved_page_back_with_flags(tmp_path):
    test_set = _test_set(tmp_path, np.full((50, 50), 250, np.uint8), Box(5, 5, 40, 40))
    test_set.reviews["P"].status = ReviewStatus.APPROVED
    test_set.reviews["P"].flagged = []
    test_set.reopen("P", [0, 0], "check the dots")
    test_set.save()
    review = TestSet.load(test_set.root).reviews["P"]
    assert review.status is ReviewStatus.CHECKED
    assert review.flagged == [0]
    assert review.notes == "check the dots"


def test_reopen_rejects_unknown_pages_and_boxes(tmp_path):
    test_set = _test_set(tmp_path, np.full((50, 50), 250, np.uint8), Box(5, 5, 40, 40))
    with pytest.raises(KeyError):
        test_set.reopen("missing", [0])
    with pytest.raises(IndexError):
        test_set.reopen("P", [1])
    assert test_set.reviews["P"].flagged == [0]  # unchanged after the error


def test_remove_tone_keeps_big_letters_whose_halo_is_thin():
    # Regression: bold letters with a 1-px halo on tone failed the ring test
    # (the 2-px ring reaches the tone) and were removed on real pages.
    gray = np.full((100, 100), 250, np.uint8)
    box = Box(10, 10, 90, 90)
    tone = gray[box.y0:box.y1, box.x0:box.x1]
    tone[::3, ::3] = 40
    letter = np.zeros_like(gray, dtype=bool)
    letter[30:70, 45:51] = True   # a bold stroke
    letter[47:53, 30:70] = True
    halo = cv2.dilate(letter.astype(np.uint8), np.ones((3, 3), np.uint8)) == 1
    gray[halo] = 250
    gray[letter] = 0
    mask = np.zeros_like(gray)
    mask[box.y0:box.y1, box.x0:box.x1][gray[box.y0:box.y1, box.x0:box.x1] < 128] = TEXT
    cleaned = remove_tone(gray, mask, box)
    assert (cleaned[letter] == TEXT).all()
    near = cv2.dilate(halo.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    dots = (mask == TEXT) & ~letter & ~near
    assert (cleaned[dots] == TEXT).mean() < 0.1


# --- Hard-case set: box editing and fills -------------------------------------

def _one_page_set(tmp_path, boxes=((10, 10, 40, 40), (50, 10, 90, 40)), flagged=(1,)):
    record = PageRecord(id="P__001_R", image="images/P__001_R.jpg", mask="masks/P__001_R.png",
                        source="manga109", width=100, height=80,
                        boxes=[list(b) for b in boxes], texts=["a"] * len(boxes),
                        box_status=["pass"] * len(boxes))
    return TestSet(tmp_path, [record], {record.id: PageReview(flagged=list(flagged))})


def test_add_box_clips_to_the_page_and_marks_it_manual(tmp_path):
    test_set = _one_page_set(tmp_path)
    index = add_box(test_set, "P__001_R", Box(95, 70, 60, 120))   # drawn bottom-up, off the page
    record = test_set.record("P__001_R")
    assert index == 2 and record.boxes[2] == [60, 70, 95, 80]
    assert record.texts[2] == "" and record.box_status[2] == MANUAL_STATUS
    assert len(record.boxes) == len(record.texts) == len(record.box_status) == 3


def test_add_box_rounds_corners_to_whole_pixels(tmp_path):
    test_set = _one_page_set(tmp_path)
    index = add_box(test_set, "P__001_R", Box(10.4, 10.6, 50.2, 60.9))
    stored = test_set.record("P__001_R").boxes[index]
    assert stored == [10, 11, 50, 61] and all(type(v) is int for v in stored)


def test_add_box_refuses_a_box_thinner_than_the_minimum(tmp_path):
    test_set = _one_page_set(tmp_path)
    with pytest.raises(ValueError, match="too small"):
        add_box(test_set, "P__001_R", Box(10, 10, 13, 50))
    assert len(test_set.record("P__001_R").boxes) == 2


def test_add_box_pads_short_status_lists_of_old_records(tmp_path):
    test_set = _one_page_set(tmp_path)
    record = test_set.record("P__001_R")
    record.texts, record.box_status = [], []
    add_box(test_set, "P__001_R", Box(0, 50, 20, 70))
    assert len(record.texts) == len(record.box_status) == 3


def test_remove_box_renumbers_the_flags(tmp_path):
    test_set = _one_page_set(tmp_path, boxes=((0, 0, 10, 10), (20, 0, 30, 10), (40, 0, 50, 10)),
                             flagged=(0, 2))
    remove_box(test_set, "P__001_R", 0)
    record, review = test_set.record("P__001_R"), test_set.reviews["P__001_R"]
    assert record.boxes == [[20, 0, 30, 10], [40, 0, 50, 10]]
    assert len(record.texts) == len(record.box_status) == 2
    assert review.flagged == [1]                       # old box 2 is now box 1
    with pytest.raises(IndexError):
        remove_box(test_set, "P__001_R", 5)


def test_box_edits_survive_save_and_load(tmp_path):
    test_set = _one_page_set(tmp_path)
    add_box(test_set, "P__001_R", Box(0, 50, 20, 70))
    remove_box(test_set, "P__001_R", 0)
    test_set.save()
    loaded = TestSet.load(tmp_path)
    assert loaded.record("P__001_R").boxes == [[50, 10, 90, 40], [0, 50, 20, 70]]
    assert loaded.reviews["P__001_R"].flagged == [0]


def test_box_at_picks_the_smallest_box_under_the_point():
    boxes = [[0, 0, 100, 100], [10, 10, 30, 30], [50, 50, 60, 60]]
    assert box_at(boxes, 15, 15) == 1
    assert box_at(boxes, 80, 20) == 0
    assert box_at(boxes, 100, 100) is None             # right/bottom edges are outside
    assert box_at([], 1, 1) is None


def _letters_page(ink, paper):
    gray = np.full((80, 100), paper, np.uint8)
    draw_letters(gray, (20, 20, 80, 60), value=ink)
    return gray


def test_fill_dark_adds_dark_letters_and_keeps_existing_paint():
    gray = _letters_page(ink=20, paper=240)
    mask = np.full(gray.shape, BACKGROUND, np.uint8)
    mask[70:75, 5:10] = TEXT                           # earlier paint elsewhere
    mask[0:3, 0:3] = IGNORE
    out = fill_box(gray, mask, Box(15, 15, 85, 65), FillMethod.DARK)
    letters = gray < 128
    assert (out[letters] == TEXT).mean() > 0.9
    assert ((out == TEXT) & ~letters).sum() < 0.5 * letters.sum()
    assert (out[70:75, 5:10] == TEXT).all() and (out[0:3, 0:3] == IGNORE).all()
    assert (mask[letters] == BACKGROUND).all()         # input untouched


def test_fill_light_finds_white_letters_on_black_that_dark_misses():
    gray = _letters_page(ink=235, paper=15)
    empty = np.full(gray.shape, BACKGROUND, np.uint8)
    box = Box(15, 15, 85, 65)
    letters = gray > 128
    light = fill_box(gray, empty, box, FillMethod.LIGHT)
    dark = fill_box(gray, empty, box, FillMethod.DARK)
    assert (light[letters] == TEXT).mean() > 0.9
    assert (dark[letters] == TEXT).mean() < 0.1        # no automatic polarity switch


def test_fill_outlined_takes_a_letter_and_its_contrasting_outline():
    # Black letters with a white outline on a black panel: DARK alone gets
    # nothing (the panel touches the box), LIGHT gets the outline, both
    # together the whole letter.
    gray = np.full((80, 100), 15, np.uint8)
    cv2.rectangle(gray, (30, 25), (70, 55), 240, -1)   # white outline area
    cv2.rectangle(gray, (34, 29), (66, 51), 10, -1)    # black letter body
    empty = np.full(gray.shape, BACKGROUND, np.uint8)
    box = Box(15, 15, 85, 65)
    whole = np.zeros(gray.shape, bool)
    whole[25:56, 30:71] = True
    outlined = fill_box(gray, empty, box, FillMethod.OUTLINED) == TEXT
    light = fill_box(gray, empty, box, FillMethod.LIGHT) == TEXT
    assert outlined[whole].mean() > 0.95 and not outlined[~whole].any()
    assert light[whole].mean() < outlined[whole].mean()


def test_fill_local_finds_letters_on_grey():
    gray = _letters_page(ink=60, paper=150)
    out = fill_box(gray, np.full(gray.shape, BACKGROUND, np.uint8), Box(15, 15, 85, 65),
                   FillMethod.LOCAL)
    assert (out[gray < 100] == TEXT).mean() > 0.8


def test_clear_box_removes_text_in_the_area_a_fill_can_paint():
    pad = AutoMaskConfig().pad_px
    mask = np.full((60, 60), TEXT, np.uint8)
    mask[0:5, 0:5] = IGNORE
    out = clear_box(mask, Box(10, 10, 30, 30))
    assert (out[10 - pad:30 + pad, 10 - pad:30 + pad] != TEXT).all()
    assert (out[0:5, 0:5] == IGNORE).all()             # unsure areas stay
    assert (out[30 + pad:, :] == TEXT).all() and (out[:, 30 + pad:] == TEXT).all()
    assert (mask[10:30, 10:30] == TEXT).all()          # input untouched


def test_clear_box_keeps_letters_of_neighbouring_boxes():
    pad = AutoMaskConfig().pad_px
    mask = np.full((60, 80), TEXT, np.uint8)
    neighbour = Box(32, 10, 60, 30)                    # 2 px right of the cleared box
    out = clear_box(mask, Box(10, 10, 30, 30), [neighbour])
    assert (out[10:30, 32:60] == TEXT).all()           # neighbour's letters stay
    assert (out[10:30, 30:32] == BACKGROUND).all()     # the gap is cleared
    assert (out[10 - pad:10, 10:30] == BACKGROUND).all()


def test_a_fill_can_always_be_cleared():
    gray = _letters_page(ink=20, paper=240)
    gray[:, 78:84] = 20                                # a stroke running past the box edge
    empty = np.full(gray.shape, BACKGROUND, np.uint8)
    box = Box(15, 15, 80, 65)
    filled = fill_box(gray, empty, box, FillMethod.OUTLINED)
    assert (filled == TEXT).any()
    assert (clear_box(filled, box) == BACKGROUND).all()
