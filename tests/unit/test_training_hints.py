"""Unit tests: page hints (unlabelled text, hard pages) and COO sound effects (D10)."""

from __future__ import annotations

import random
import zipfile

import numpy as np
import pytest
import torch

from training.detection.dataset.automask import BACKGROUND, IGNORE, TEXT
from training.detection.dataset.export import PageRecord
from training.detection.dataset.manga109 import Box, Manga109Error
from training.detection.dataset.sfx import parse_coo, read_sfx_boxes
from training.detection.model.inference import Detections
from training.detection.train.data import (
    AugmentConfig,
    PageDataset,
    augment,
    augment_page,
    with_hard_pages,
)
from training.detection.train.hints import (
    PageHint,
    base_page_id,
    boxed_ink_recall,
    page_hint,
    paint_ignore,
    read_hints,
    summarize,
    unboxed_regions,
    write_hints,
)


def _record(pid="B__000_R", source="manga109", boxes=((50, 100, 80, 200),), book="B",
            index=0, side="R"):
    return PageRecord(id=pid, image=f"{pid}.png", mask=f"{pid}_m.png", source=source,
                      width=300, height=400, boxes=[list(b) for b in boxes],
                      texts=["x"] * len(boxes), box_status=["pass"] * len(boxes),
                      book=book, index=index, side=side)


# ---- unboxed regions -------------------------------------------------------

def test_a_found_block_outside_every_label_becomes_a_padded_region():
    found = np.array([[200, 20, 260, 90]], np.float32)
    regions = unboxed_regions(found, [[50, 100, 80, 200]], (400, 300), pad=4)
    assert regions == [[196, 16, 264, 94]]


def test_a_found_block_on_labelled_text_is_not_a_region():
    found = np.array([[48, 98, 82, 202], [55, 120, 120, 180]], np.float32)
    # The second box is about half on the label: still mostly labelled text.
    assert unboxed_regions(found, [[50, 100, 80, 200]], (400, 300)) == []
    # Mostly off the label (only ~15% on it): unlabelled text, kept.
    beside = np.array([[75, 120, 140, 180]], np.float32)
    assert unboxed_regions(beside, [[50, 100, 80, 200]], (400, 300), pad=0) == [[75, 120, 140, 180]]


def test_a_found_sound_effect_stays_background():
    found = np.array([[200, 20, 260, 90], [10, 300, 60, 380]], np.float32)
    regions = unboxed_regions(found, [], (400, 300), sfx_boxes=[Box(195, 15, 265, 95)], pad=0)
    assert regions == [[10, 300, 60, 380]]


def test_tiny_found_boxes_are_dropped_and_regions_stay_on_the_page():
    found = np.array([[0, 0, 5, 5], [280, 380, 300, 400]], np.float32)
    regions = unboxed_regions(found, [], (400, 300), min_area=100, pad=10)
    assert regions == [[270, 370, 300, 400]]


# ---- hard pages ------------------------------------------------------------

def _page_with_ink():
    gray = np.full((400, 300), 250, np.uint8)
    mask = np.full((400, 300), BACKGROUND, np.uint8)
    gray[100:200, 50:80] = 10           # 3000 dark ink pixels in the label box
    mask[100:200, 50:80] = TEXT
    gray[300:310, 200:210] = 10         # ink outside any box: not counted
    mask[300:310, 200:210] = TEXT
    return gray, mask


def test_boxed_ink_recall_counts_only_dark_labelled_ink_inside_boxes():
    gray, mask = _page_with_ink()
    gray[100:110, 50:80] = 230          # light "paint": not ink
    predicted = np.zeros_like(mask, dtype=bool)
    predicted[110:150, 50:80] = True    # 1200 of the 2700 dark pixels
    recall, ink = boxed_ink_recall(gray, mask, [[50, 100, 80, 200]], predicted)
    assert ink == 2700
    assert recall == pytest.approx(1200 / 2700)


def test_a_page_whose_labelled_ink_is_mostly_missed_is_hard():
    gray, mask = _page_with_ink()
    record = _record()
    missed = Detections(np.zeros((0, 4), np.float32), np.zeros(0, np.float32),
                        np.zeros(mask.shape, np.float32))
    hint = page_hint(record, gray, mask, missed)
    assert hint.hard and hint.ink_recall == 0.0
    found = Detections(np.array([[50, 100, 80, 200]], np.float32), np.ones(1, np.float32),
                       (mask == TEXT).astype(np.float32))
    assert not page_hint(record, gray, mask, found).hard


def test_a_page_with_too_little_labelled_ink_is_not_judged():
    gray = np.full((400, 300), 250, np.uint8)
    mask = np.full((400, 300), BACKGROUND, np.uint8)
    gray[100:105, 50:60], mask[100:105, 50:60] = 10, TEXT   # 50 px < min_ink
    empty = Detections(np.zeros((0, 4), np.float32), np.zeros(0, np.float32),
                       np.zeros(mask.shape, np.float32))
    hint = page_hint(_record(), gray, mask, empty, min_ink=200)
    assert hint.ink_recall is None and not hint.hard


def test_hints_round_trip_through_a_file(tmp_path):
    hints = [PageHint("a", [[1, 2, 3, 4]], 0.5, True), PageHint("b")]
    write_hints(tmp_path / "h" / "hints.jsonl", hints)
    back = read_hints(tmp_path / "h" / "hints.jsonl")
    assert back == {"a": hints[0], "b": hints[1]}
    assert summarize(hints) == {"pages": 2, "pages_with_ignore": 1, "ignore_regions": 1,
                                "hard_pages": 1}


def test_paint_ignore_never_overwrites_labelled_text():
    mask = np.full((20, 20), BACKGROUND, np.uint8)
    mask[5:10, 5:10] = TEXT
    out = paint_ignore(mask, [[0, 0, 12, 12]])
    assert (out[5:10, 5:10] == TEXT).all()
    assert out[0, 0] == IGNORE and out[15, 15] == BACKGROUND
    assert mask[0, 0] == BACKGROUND  # the input is not changed


def test_a_synthetic_page_uses_the_hints_of_its_base_page():
    assert base_page_id(_record()) == "B__000_R"
    synthetic = _record(pid="syn_000007", source="synthetic", book="Book3", index=12, side="L")
    assert base_page_id(synthetic) == "Book3__012_L"


def test_hard_real_pages_are_repeated_and_others_kept_once(tmp_path):
    hard, easy = _record(pid="hard"), _record(pid="easy")
    synthetic = _record(pid="syn_000001", source="synthetic")
    items = [(tmp_path, hard), (tmp_path, easy), (tmp_path, synthetic)]
    hints = {"hard": PageHint("hard", hard=True), "easy": PageHint("easy"),
             "syn_000001": PageHint("syn_000001", hard=True)}
    ids = [r.id for _, r in with_hard_pages(items, hints, 3)]
    assert ids.count("hard") == 3 and ids.count("easy") == 1 and ids.count("syn_000001") == 1
    assert with_hard_pages(items, hints, 1) == items


# ---- crops and dataset -----------------------------------------------------

def test_augment_page_moves_regions_with_the_same_crop_as_augment():
    gray, mask = _page_with_ink()
    boxes = np.array([[50, 100, 80, 200]], np.float32)
    regions = np.array([[190, 290, 220, 320]], np.float32)
    # Scale 0.5 (long side 400 -> 200) and a crop bigger than the scaled
    # page: the region is inside the crop, moved by the same scale and offset.
    config = AugmentConfig(crop=256, long_side=200, scale_range=(1.0, 1.0), blur_probability=0)
    for seed in range(5):
        image, out_mask, out_boxes = augment(gray, mask, boxes, config, random.Random(seed))
        image2, out_mask2, out_boxes2, out_regions = augment_page(gray, mask, boxes, regions,
                                                                  config, random.Random(seed))
        assert np.array_equal(image, image2) and np.array_equal(out_mask, out_mask2)
        assert np.array_equal(out_boxes, out_boxes2)
        offset = boxes[0] * 0.5 - out_boxes[0]        # [x0, y0, x0, y0] of the crop
        assert len(out_regions) == 1
        assert np.allclose(out_regions[0], regions[0] * 0.5 - offset)


def test_dataset_marks_hint_regions_dont_know_in_mask_and_box_targets(tmp_path):
    import cv2

    gray, mask = _page_with_ink()
    record = _record(pid="Book0__000_R", book="Book0")
    cv2.imwrite(str(tmp_path / record.image), gray)
    cv2.imwrite(str(tmp_path / record.mask), mask)
    # The whole page is "don't know" except the labelled box.
    hints = {record.id: PageHint(record.id, [[0, 0, 300, 400]])}
    # A crop larger than the page holds all of it, whatever torch's random
    # state (the dataset draws from it) is when other tests ran first.
    torch.manual_seed(0)
    config = AugmentConfig(crop=512, long_side=400, scale_range=(1.0, 1.0))
    with_hints = PageDataset([(tmp_path, record)], config, hints=hints)
    without = PageDataset([(tmp_path, record)], config)
    _, item_mask, _, (labels, _, _, ignore) = with_hints[0]
    assert (item_mask.numpy() == IGNORE).any() and (item_mask.numpy() == TEXT).any()
    assert ignore.any() and not (ignore & labels).any()   # positives are never ignored
    _, plain_mask, _, (_, _, _, no_ignore) = without[0]
    assert not no_ignore.any() and not (plain_mask.numpy() == IGNORE).any()


# ---- COO sound effects -----------------------------------------------------

COO = """<?xml version='1.0' encoding='utf-8'?>
<book title="Book0"><pages>
  <page height="400" index="0" width="600">
    <onomatopoeia id="1" x0="350" y0="10" x1="400" y1="12" x2="390" y2="60"
                  x3="355" y3="55">ドン</onomatopoeia>
    <onomatopoeia id="2" x0="280" y0="100" x1="320" y1="100" x2="320" y2="140"
                  x3="280" y3="140">ガ</onomatopoeia>
  </page>
  <page height="400" index="1" width="300">
    <onomatopoeia id="3" x0="5" y0="5" x1="50" y1="5" x2="50" y2="30">バ</onomatopoeia>
  </page>
  <page height="400" index="2" width="600" />
</pages></book>"""


def test_parse_coo_cuts_spreads_into_pages_like_the_text_boxes():
    pages = parse_coo(COO, "Book0")
    assert pages["Book0__000_R"] == [Box(50, 10, 100, 60), Box(0, 100, 20, 140)]
    assert pages["Book0__000_L"] == [Box(280, 100, 300, 140)]
    assert pages["Book0__001_F"] == [Box(5, 5, 50, 30)]
    assert "Book0__002_R" not in pages


def test_read_sfx_boxes_reads_a_release_folder_or_its_zip(tmp_path):
    folder = tmp_path / "Manga109" / "annotations_COO"
    folder.mkdir(parents=True)
    (folder / "Book0.xml").write_text(COO, encoding="utf-8")
    (folder / "Book1.xml").write_text(COO.replace("Book0", "Book1"), encoding="utf-8")
    from_folder = read_sfx_boxes(tmp_path / "Manga109", {"Book0"})
    assert set(from_folder) == {"Book0__000_R", "Book0__000_L", "Book0__001_F"}
    archive = tmp_path / "release.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(folder / "Book0.xml", "Manga109_released/annotations_COO/Book0.xml")
        zf.writestr("Manga109_released/annotations/Book0.xml", "<book/>")  # not COO
    assert read_sfx_boxes(archive) == from_folder


def test_read_sfx_boxes_fails_clearly_without_coo_annotations(tmp_path):
    with pytest.raises(Manga109Error):
        read_sfx_boxes(tmp_path)
    with pytest.raises(Manga109Error):
        parse_coo("<book><pages>", "Bad")
