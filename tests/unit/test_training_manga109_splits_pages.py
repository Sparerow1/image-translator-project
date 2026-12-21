"""Unit tests: Manga109 reader, book-level splits and spread cutting (D10)."""

from __future__ import annotations

import pytest

from training.detection.dataset.manga109 import (
    Box,
    Manga109Error,
    SpreadAnnotation,
    TextBox,
    read_book,
    read_books,
)
from training.detection.dataset.pages import cut_spread
from training.detection.dataset.splits import Splits, make_splits


def test_read_books_lists_titles_in_file_order(fake_manga109):
    assert read_books(fake_manga109) == [f"Book{i}" for i in range(5)]


def test_read_books_rejects_folder_without_books_txt(tmp_path):
    with pytest.raises(Manga109Error):
        read_books(tmp_path)


def test_read_book_parses_pages_boxes_and_text(fake_manga109):
    spreads = read_book(fake_manga109, "Book0")
    assert [s.index for s in spreads] == [0, 1]
    first = spreads[0]
    assert (first.width, first.height) == (400, 200)
    assert first.image_path == fake_manga109 / "images" / "Book0" / "000.jpg"
    assert first.texts[0] == TextBox(Box(250, 40, 290, 120), "右00テキスト")


def test_read_book_clips_boxes_and_drops_empty_ones(tmp_path):
    (tmp_path / "annotations").mkdir()
    (tmp_path / "annotations" / "B.xml").write_text(
        '<book><pages><page index="0" width="100" height="50">'
        '<text xmin="-5" ymin="10" xmax="120" ymax="60">a</text>'
        '<text xmin="30" ymin="10" xmax="30" ymax="20">empty</text>'
        "</page></pages></book>", encoding="utf-8")
    (spread,) = read_book(tmp_path, "B")
    assert [t.box for t in spread.texts] == [Box(0, 10, 100, 50)]


def test_read_book_raises_on_missing_or_broken_xml(tmp_path):
    with pytest.raises(Manga109Error):
        read_book(tmp_path, "Missing")
    (tmp_path / "annotations").mkdir()
    (tmp_path / "annotations" / "Bad.xml").write_text("<book>", encoding="utf-8")
    with pytest.raises(Manga109Error):
        read_book(tmp_path, "Bad")


# --- splits -------------------------------------------------------------

BOOKS = [f"Title{i:03d}" for i in range(109)]


def test_make_splits_is_disjoint_complete_and_sized():
    splits = make_splits(BOOKS)
    train, val, test = set(splits.train), set(splits.val), set(splits.test)
    assert (len(train), len(val), len(test)) == (87, 11, 11)
    assert not (train & val or train & test or val & test)
    assert train | val | test == set(BOOKS)


def test_make_splits_ignores_input_order_and_depends_on_seed():
    assert make_splits(BOOKS) == make_splits(list(reversed(BOOKS)))
    assert make_splits(BOOKS, seed=1).test != make_splits(BOOKS, seed=2).test


def test_make_splits_rejects_too_few_books():
    with pytest.raises(ValueError):
        make_splits(["a", "b"], val_count=1, test_count=1)


def test_splits_save_load_round_trip_and_lookup(tmp_path):
    splits = make_splits(BOOKS)
    splits.save(tmp_path / "s" / "splits.json")
    loaded = Splits.load(tmp_path / "s" / "splits.json")
    assert loaded == splits
    assert loaded.split_of(splits.test[0]) == "test"
    with pytest.raises(KeyError):
        loaded.split_of("not a book")


# --- spread cutting -----------------------------------------------------

def _spread(texts, width=400, height=200):
    return SpreadAnnotation("B", 0, width, height, None, [TextBox(b, "t") for b in texts])


def test_cut_spread_returns_right_page_first_with_shifted_boxes():
    right, left = cut_spread(_spread([Box(250, 10, 290, 50), Box(10, 10, 50, 50)]))
    assert (right.side, right.x_offset, right.width) == ("R", 200, 200)
    assert [t.box for t in right.texts] == [Box(50, 10, 90, 50)]
    assert (left.side, left.x_offset) == ("L", 0)
    assert [t.box for t in left.texts] == [Box(10, 10, 50, 50)]


def test_cut_spread_keeps_big_parts_and_ignores_slivers_of_crossing_boxes():
    # 80% on the right page, 20% on the left.
    right, left = cut_spread(_spread([Box(180, 0, 280, 20)]))
    assert [t.box for t in right.texts] == [Box(0, 0, 80, 20)]
    assert left.texts == [] and left.ignore == [Box(180, 0, 200, 20)]


def test_cut_spread_keeps_single_portrait_page_whole():
    (page,) = cut_spread(_spread([Box(1, 1, 5, 5)], width=100, height=150))
    assert (page.side, page.x_offset, page.width) == ("F", 0, 100)
    assert len(page.texts) == 1
