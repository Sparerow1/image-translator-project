"""Integration: the hard-case set from fake Manga109 pages plus an outside page (D10).

Builds the set with the real export and drafting code, edits boxes and
paint the way the review tool does, then scores the approved pages as the
``hardset`` split (``erase-check``, with a fake CTD so nothing downloads).
"""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from training.detection.__main__ import main as cli_main
from training.detection.dataset.automask import BACKGROUND, TEXT
from training.detection.dataset.export import export_manga109, read_labels, write_image
from training.detection.dataset.manga109 import Box
from training.detection.dataset.splits import make_splits
from training.detection.evaluate import erase_check
from training.detection.evaluate.scores import split_records
from training.detection.testset.core import (
    FillMethod,
    ReviewStatus,
    TestSet,
    add_box,
    build_hard_set,
    fill_box,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def exported(fake_manga109, tmp_path):
    out = tmp_path / "out"
    splits = make_splits([f"Book{i}" for i in range(5)], val_count=1, test_count=1)
    export_manga109(fake_manga109, out, splits=splits, workers=1)
    return out


@pytest.fixture
def outside_page(tmp_path):
    """A colour page with a white-on-black title, like a modern magazine page."""
    page = np.full((300, 200, 3), 250, np.uint8)
    cv2.rectangle(page, (20, 20), (180, 80), (0, 0, 0), -1)
    for x in range(40, 170, 30):
        cv2.rectangle(page, (x, 35), (x + 15, 65), (255, 255, 255), -1)
    path = tmp_path / "pages" / "131.png"
    path.parent.mkdir()
    cv2.imwrite(str(path), page)
    return path


def _test_ids(out, count=2):
    return [r.id for r in read_labels(out / "manga109" / "test" / "labels.jsonl")
            if r.boxes][:count]


def test_hard_set_keeps_page_order_drafts_manga109_and_adds_outside_pages(exported,
                                                                          outside_page):
    ids = _test_ids(exported)[::-1]
    hard = build_hard_set(exported, ids, [outside_page])
    assert [r.id for r in hard.records] == [*ids, "samples__131"]
    assert hard.root == exported / "hardset"
    for pid in ids:                                   # same drafts as the test set
        record = hard.record(pid)
        assert record.boxes and len(record.box_status) == len(record.boxes)
        mask = cv2.imread(str(hard.mask_path(pid)), cv2.IMREAD_GRAYSCALE)
        assert (mask == TEXT).any()
        assert hard.reviews[pid].flagged == [i for i, s in enumerate(record.box_status)
                                             if s == "fail"]
    outside = hard.record("samples__131")
    assert outside.boxes == [] and outside.source == outside.book == "samples"
    gray = cv2.imread(str(hard.image_path("samples__131")), cv2.IMREAD_UNCHANGED)
    assert gray.ndim == 2 and gray.shape == (outside.height, outside.width) == (300, 200)
    assert (cv2.imread(str(hard.mask_path("samples__131")), 0) == BACKGROUND).all()
    assert TestSet.load(hard.root).reviews == hard.reviews


def test_hard_set_refuses_to_overwrite_unknown_ids_and_duplicates(exported, outside_page):
    ids = _test_ids(exported, 1)
    with pytest.raises(KeyError):
        build_hard_set(exported, ["NoSuchBook__000_L"])
    with pytest.raises(ValueError, match="twice"):
        build_hard_set(exported, ids + ids)
    bad = outside_page.with_name("broken.png")
    bad.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="read"):
        build_hard_set(exported, ids, [bad])
    assert not (exported / "hardset").exists()        # nothing half-written
    build_hard_set(exported, ids, out=exported / "hs")
    with pytest.raises(FileExistsError):
        build_hard_set(exported, ids, out=exported / "hs")


def test_drawn_box_and_light_fill_label_an_outside_page(exported, outside_page):
    hard = build_hard_set(exported, [], [outside_page])
    pid = "samples__131"
    index = add_box(hard, pid, Box(25, 25, 176, 76))
    gray = cv2.imread(str(hard.image_path(pid)), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(hard.mask_path(pid)), cv2.IMREAD_GRAYSCALE)
    mask = fill_box(gray, mask, Box(*hard.record(pid).boxes[index]), FillMethod.LIGHT)
    letters = gray > 128
    letters[:25] = letters[76:] = False                # paper around the panel is light too
    letters[:, :20] = letters[:, 181:] = False
    assert (mask[letters] == TEXT).mean() > 0.9
    assert not (mask[gray < 128] == TEXT).any()        # the black panel stays unpainted


def test_only_approved_hard_pages_are_scored_and_erase_check_runs(exported, outside_page,
                                                                   monkeypatch, capsys):
    ids = _test_ids(exported)
    hard = build_hard_set(exported, ids, [outside_page])
    pid = "samples__131"
    add_box(hard, pid, Box(25, 25, 176, 76))
    gray = cv2.imread(str(hard.image_path(pid)), cv2.IMREAD_GRAYSCALE)
    mask = fill_box(gray, np.full(gray.shape, BACKGROUND, np.uint8), Box(25, 25, 176, 76),
                    FillMethod.LIGHT)
    write_image(hard.mask_path(pid), mask)
    for page in (ids[0], pid):
        hard.reviews[page].status = ReviewStatus.APPROVED
    hard.save()

    base, records = split_records(exported, "hardset")
    assert base == exported / "hardset" and [r.id for r in records] == [ids[0], pid]

    class _Nothing:                                    # finds no text: all ink is left
        def detect_with_mask(self, image):
            return [], np.zeros((image.height, image.width), np.uint8)

    monkeypatch.setattr(erase_check, "make_ctd", _Nothing)
    assert cli_main(["erase-check", "--ctd", "--data", str(exported),
                     "--split", "hardset"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["pages"] == 2 and result["boxes"] == 0
    assert result["box_recall"] == 0 and result["stray_px_per_page"] == 0
    # All labelled text is left: the Manga109 page's dark ink, and (only in
    # text_left) the white letters of the outside page.
    assert result["ink_left_pct"] == 100.0
    assert result["text_left_pct"] == result["text_left_outside_box_pct"] == 100.0


def test_cli_hardset_and_review_set_choice(exported, outside_page, capsys, monkeypatch):
    pages = exported / "ids.json"
    pages.write_text(json.dumps(_test_ids(exported)))
    assert cli_main(["hardset", "--pages", str(pages), "--images", str(outside_page),
                     "--out", str(exported)]) == 0
    assert "3 hard-case pages" in capsys.readouterr().out
    assert cli_main(["hardset", "--pages", str(pages), "--out", str(exported)]) == 2
    assert "already exists" in capsys.readouterr().err
    assert cli_main(["hardset", "--pages", str(exported / "missing.json"),
                     "--out", str(exported / "other")]) == 2
    assert "hardset:" in capsys.readouterr().err       # a clear message, no traceback

    opened = []
    monkeypatch.setattr("training.detection.testset.review_tool.run", opened.append)
    cli_main(["review", "--out", str(exported), "--set", "hardset"])
    cli_main(["review", "--out", str(exported)])
    assert opened == [exported / "hardset", exported / "testset"]
