"""Integration: Manga109 export → synthetic pages → test set, on a fake dataset (D10).

Runs the real data tools end to end on a tiny Manga109-style folder made by
``tests/conftest.py`` (drawn letters, screentone boxes). Only the fonts are
test fonts; nothing touches the network or the real dataset.
"""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from training.detection.__main__ import main as cli_main
from training.detection.dataset.automask import BACKGROUND, IGNORE, TEXT
from training.detection.dataset.export import export_manga109, read_labels
from training.detection.dataset.splits import Splits, make_splits
from training.detection.synthetic.generate import SyntheticConfig, make_synthetic_set
from training.detection.testset.core import ReviewStatus, TestSet, build_test_set

pytestmark = pytest.mark.integration

BOOKS = [f"Book{i}" for i in range(5)]


@pytest.fixture
def splits() -> Splits:
    return make_splits(BOOKS, val_count=1, test_count=1)


@pytest.fixture
def exported(fake_manga109, tmp_path, splits):
    out = tmp_path / "out"
    summary = export_manga109(fake_manga109, out, splits=splits, workers=1)
    return out, summary


def _read(path):
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


def test_export_writes_pages_masks_and_labels_per_book_split(exported, splits):
    out, summary = exported
    assert Splits.load(out / "splits.json") == splits
    assert summary["train"]["pages"] == 3 * 2 * 2  # 3 books x 2 spreads x 2 pages
    assert summary["test"]["pages"] == summary["val"]["pages"] == 4
    for name in ("train", "val", "test"):
        split_dir = out / "manga109" / name
        records = read_labels(split_dir / "labels.jsonl")
        assert {r.book for r in records} <= set(getattr(splits, name))
        assert len({r.id for r in records}) == len(records)
        for record in records:
            gray, mask = _read(split_dir / record.image), _read(split_dir / record.mask)
            assert gray.shape == mask.shape == (record.height, record.width) == (200, 200)
            assert set(np.unique(mask)) <= {BACKGROUND, IGNORE, TEXT}
            assert len(record.boxes) == len(record.texts) == len(record.box_status)


def test_export_masks_follow_the_quality_check(exported):
    out, summary = exported
    split_dir = out / "manga109" / "train"
    for record in read_labels(split_dir / "labels.jsonl"):
        mask = _read(split_dir / record.mask)
        for (x0, y0, x1, y1), status in zip(record.boxes, record.box_status, strict=True):
            inside = mask[y0:y1, x0:x1]
            if status == "pass":
                assert (inside == TEXT).any() and IGNORE not in inside
            else:
                assert (inside == IGNORE).all()
    # Every left page has one screentone box, which must fail.
    assert summary["train"]["boxes"] - summary["train"]["boxes_pass"] == 3 * 2


def test_export_skips_annotated_pages_without_an_image(fake_manga109, tmp_path, splits):
    (fake_manga109 / "images" / "Book0" / "001.jpg").unlink()
    summary = export_manga109(fake_manga109, tmp_path / "o", splits=splits,
                              books=["Book0"])
    assert summary[splits.split_of("Book0")]["pages"] == 2


def test_synthetic_pages_add_exactly_labelled_text(exported, tmp_path, make_font):
    out, _ = exported
    train = read_labels(out / "manga109" / "train" / "labels.jsonl")
    chars = "".join({ch for r in train for t in r.texts for ch in t})
    font = make_font(tmp_path / "fonts" / "T.ttf", chars)
    config = SyntheticConfig(blocks=(2, 3), font_px=(12, 16), chars_per_line=(2, 4),
                             lines=(1, 2), placement_tries=200, min_contrast=0)
    blocks = make_synthetic_set(out, out, 4, [font], seed=5, config=config)
    assert blocks > 0
    split_dir = out / "synthetic" / "train"
    records = read_labels(split_dir / "labels.jsonl")
    assert [r.id for r in records] == [f"syn_{n:06d}" for n in range(4)]
    base = {r.id: r for r in train}
    added = 0
    for record in records:
        original = base[f"{record.book}__{record.index:03d}_{record.side}"]
        assert record.source == "synthetic"
        assert record.boxes[:len(original.boxes)] == original.boxes  # real labels kept
        new_boxes = record.boxes[len(original.boxes):]
        assert record.box_status[len(original.boxes):] == ["pass"] * len(new_boxes)
        mask = _read(split_dir / record.mask)
        for x0, y0, x1, y1 in new_boxes:
            assert (mask[y0:y1, x0:x1] == TEXT).any()
            for ox0, oy0, ox1, oy1 in original.boxes:  # never drawn over real text
                assert x1 <= ox0 or ox1 <= x0 or y1 <= oy0 or oy1 <= y0
        added += len(new_boxes)
        # only train-split text is used
        for text in record.texts[len(original.boxes):]:
            assert any("".join(t.split()).startswith(text) for r in train for t in r.texts)
    assert added == blocks


def test_synthetic_set_is_reproducible_with_a_seed(exported, tmp_path, make_font):
    out, _ = exported
    font = make_font(tmp_path / "fonts" / "T.ttf", "右左テキストです0123456789")
    config = SyntheticConfig(min_contrast=0, placement_tries=200)
    make_synthetic_set(out, tmp_path / "a", 2, [font], seed=9, config=config)
    make_synthetic_set(out, tmp_path / "b", 2, [font], seed=9, config=config)
    a = (tmp_path / "a" / "synthetic" / "train" / "labels.jsonl").read_text()
    b = (tmp_path / "b" / "synthetic" / "train" / "labels.jsonl").read_text()
    assert a == b


def test_det_v4_blocks_are_labelled_for_any_number_of_workers(exported, tmp_path,
                                                          make_font):
    out, _ = exported
    font = make_font(tmp_path / "fonts" / "T.ttf", "右左テキストです0123456789", vertical=True)
    config = SyntheticConfig(blocks=(0, 0), lettering_prob=1.0, side_text_prob=1.0,
                             note_prob=1.0, note_font_px=(8, 10),
                             lettering_font_px=(12, 30), side_title_font_px=(12, 20),
                             side_editorial_font_px=(8, 12), min_contrast=20)
    blocks = make_synthetic_set(out, tmp_path / "one", 4, [font], seed=2, config=config)
    assert make_synthetic_set(out, tmp_path / "two", 4, [font], seed=2, config=config,
                              workers=2) == blocks > 0
    base = {r.id: r for r in read_labels(out / "manga109" / "train" / "labels.jsonl")}
    one, two = (tmp_path / n / "synthetic" / "train" for n in ("one", "two"))
    records = read_labels(one / "labels.jsonl")
    assert (one / "labels.jsonl").read_text() == (two / "labels.jsonl").read_text()
    for record in records:
        mask = _read(one / record.mask)
        assert np.array_equal(mask, _read(two / record.mask))
        assert np.array_equal(_read(one / record.image), _read(two / record.image))
        real = base[f"{record.book}__{record.index:03d}_{record.side}"].boxes
        for x0, y0, x1, y1 in record.boxes[len(real):]:
            assert (mask[y0:y1, x0:x1] == TEXT).any()
            for ox0, oy0, ox1, oy1 in real:
                assert x1 <= ox0 or ox1 <= x0 or y1 <= oy0 or oy1 <= y0


def test_test_set_uses_only_test_books_and_flags_failed_boxes(exported, splits):
    out, _ = exported
    test_set = build_test_set(out, count=10)
    assert {r.book for r in test_set.records} == set(splits.test)
    assert len(test_set.records) == 4  # every test page with text
    for record in test_set.records:
        review = test_set.reviews[record.id]
        assert review.status is ReviewStatus.DRAFT
        assert review.flagged == [i for i, s in enumerate(record.box_status) if s == "fail"]
        mask = _read(test_set.mask_path(record.id))
        assert (mask == _read(out / "testset" / "drafts" / f"{record.id}.png")).all()
        for x0, y0, x1, y1 in record.boxes:  # drafts everywhere, no ignore in boxes
            assert IGNORE not in mask[y0:y1, x0:x1]
    reloaded = TestSet.load(out / "testset")
    assert reloaded.reviews == test_set.reviews


def test_test_set_is_never_overwritten(exported):
    out, _ = exported
    build_test_set(out, count=2)
    with pytest.raises(FileExistsError):
        build_test_set(out, count=2)


def test_cli_export_and_testset(fake_manga109, tmp_path, capsys):
    out = tmp_path / "cli"
    make_splits(BOOKS, val_count=1, test_count=1).save(out / "splits.json")
    assert cli_main(["export", "--manga109", str(fake_manga109), "--out", str(out),
                     "--workers", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["test"]["pages"] == 4
    assert cli_main(["testset", "--out", str(out), "--count", "3"]) == 0
    assert "3 test pages" in capsys.readouterr().out


def test_cli_synthetic_without_fonts_fails_clearly(tmp_path, capsys):
    code = cli_main(["synthetic", "--out", str(tmp_path), "--font-dir", str(tmp_path / "none")])
    assert code == 1
    assert "fonts" in capsys.readouterr().err


def test_partial_re_export_keeps_the_other_books(exported, fake_manga109, splits):
    # Regression (QA): exporting only some books used to replace the whole
    # split's labels.jsonl with just those books.
    out, summary = exported
    book = splits.train[0]
    again = export_manga109(fake_manga109, out, splits=splits, books=[book])
    records = read_labels(out / "manga109" / "train" / "labels.jsonl")
    assert {r.book for r in records} == set(splits.train)
    assert again["train"] == summary["train"]
    assert len({r.id for r in records}) == len(records)
