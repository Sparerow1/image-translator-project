"""Unit tests: the validation that picks a training round (D10)."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

from training.detection.dataset.automask import BACKGROUND, IGNORE, TEXT
from training.detection.dataset.export import PageRecord
from training.detection.evaluate import scores as scores_module
from training.detection.evaluate.erase_check import apply_hint
from training.detection.evaluate.pool import WAITING_PER_WORKER, score_in_pool
from training.detection.evaluate.scores import split_records
from training.detection.evaluate.validation import (
    MAX_STRAY,
    MAX_STRAY_WITH_HINTS,
    erase_score,
    validate_detector,
)
from training.detection.model.inference import Detections
from training.detection.train.hints import PageHint

LETTERS = (slice(25, 55), slice(25, 35))      # rows, columns
LABEL = [20, 20, 40, 60]
UNLABELLED = [60, 80, 90, 100]


def _part(left, stray=1000.0):
    return {"text_left_pct": left, "stray_px_per_page": stray}


# --- erase_score -------------------------------------------------------------

def test_erase_score_is_100_minus_the_geometric_mean_of_text_left():
    assert erase_score(_part(1.0), _part(4.0)) == pytest.approx(98.0)
    assert erase_score(_part(3.0), None) == pytest.approx(97.0)


def test_halving_the_text_left_counts_the_same_on_either_set():
    assert erase_score(_part(0.5), _part(4.0)) == pytest.approx(
        erase_score(_part(1.0), _part(2.0)))


def test_a_set_with_nothing_left_does_not_hide_the_other():
    assert erase_score(_part(0.0), _part(1.0)) > erase_score(_part(0.0), _part(9.0))


def test_a_round_over_the_art_limit_ranks_below_every_round_within_it():
    erases_everything = erase_score(_part(0.0, MAX_STRAY + 1), _part(0.0))
    finds_nothing = erase_score(_part(100.0, MAX_STRAY), _part(100.0))
    assert erases_everything < finds_nothing
    # Among rounds over the limit, less erased art is better.
    assert erase_score(_part(0.0, 9 * MAX_STRAY), _part(0.0)) < erases_everything


def test_det_v4_rounds_are_ranked_by_what_they_leave_not_by_score_v2():
    # Measured 2026-12-25 on 596 real and 600 hard validation pages. score_v2
    # on ordinary pages picked round 2, no better than det-v3 on hard text.
    text_left = {2: (0.553, 3.166), 6: (0.478, 2.521), 7: (0.639, 2.380), 8: (0.543, 2.386)}
    ranked = {n: erase_score(_part(real), _part(hard)) for n, (real, hard) in text_left.items()}
    assert max(ranked, key=ranked.get) == 6 and min(ranked, key=ranked.get) == 2


# --- Which pages -------------------------------------------------------------

def _record(name, book="Book", boxes=(LABEL,), **extra):
    return PageRecord(id=name, image=f"{name}.png", mask=f"{name}-mask.png", source="manga109",
                      width=100, height=120, boxes=[list(b) for b in boxes], book=book, **extra)


def _write_labels(folder: Path, records):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "labels.jsonl").write_text("".join(r.to_json() + "\n" for r in records),
                                         encoding="utf-8")


@pytest.mark.parametrize("limit", [11, 30, 300, 1199])
def test_a_page_limit_reaches_every_book_in_proportion(tmp_path, limit):
    # Regression: 300 of 2,384 val pages stepped by 7 and stopped at page
    # 2,100, so the last book was never scored.
    books = [f"B{n:02d}" for n in range(11) for _ in range(217)]
    _write_labels(tmp_path / "manga109" / "val",
                  [_record(f"p{i}", book) for i, book in enumerate(books)])
    _, records = split_records(tmp_path, "val", limit)
    counts = [sum(r.book == f"B{n:02d}" for r in records) for n in range(11)]
    assert len({r.id for r in records}) == limit == sum(counts)
    assert min(counts) >= 1 and max(counts) - min(counts) <= 1


def test_a_limit_above_the_page_count_gives_every_page(tmp_path):
    _write_labels(tmp_path / "manga109" / "val", [_record("a"), _record("b")])
    assert [r.id for r in split_records(tmp_path, "val", 5)[1]] == ["a", "b"]


def test_val_hard_is_the_synthetic_pages_of_the_val_books(tmp_path):
    _write_labels(tmp_path / "synthetic" / "val", [_record("s")])
    base, records = split_records(tmp_path, scores_module.VAL_HARD)
    assert base == tmp_path / "synthetic" / "val" and [r.id for r in records] == ["s"]


# --- Unlabelled text ---------------------------------------------------------

def _truth():
    truth = np.full((120, 100), BACKGROUND, np.uint8)
    truth[LETTERS] = TEXT
    return truth


def test_apply_hint_excuses_only_unmatched_boxes_on_unlabelled_text():
    boxes = np.array([LABEL, UNLABELLED, [0, 0, 15, 15]], np.float32)
    hints = {"p": PageHint("p", [UNLABELLED, LABEL])}     # a hint over the label, too
    truth, excused = apply_hint(hints, _record("p"), _truth(), boxes[:1], boxes)
    assert excused.tolist() == [False, True, False]
    assert (truth[80:100, 60:90] == IGNORE).all() and (truth[LETTERS] == TEXT).all()


def test_apply_hint_without_a_hint_changes_nothing():
    boxes = np.array([UNLABELLED], np.float32)
    truth, excused = apply_hint({}, _record("p"), _truth(), np.array([LABEL], np.float32), boxes)
    assert np.array_equal(truth, _truth()) and not excused.any()


# --- validate_detector -------------------------------------------------------

def _dataset(root: Path, *, hard: bool = True):
    """Two real pages with one labelled block and one unlabelled; one hard page."""
    for folder, names in (("manga109", ("r0", "r1")), ("synthetic", ("s0",) if hard else ())):
        if not names:
            continue
        base = root / folder / "val"
        _write_labels(base, [_record(name) for name in names])
        for name in names:
            gray = np.full((120, 100), 250, np.uint8)
            gray[LETTERS] = 10
            cv2.imwrite(str(base / f"{name}.png"), gray)
            cv2.imwrite(str(base / f"{name}-mask.png"), _truth())
    return root


def _detector(*boxes, mask_boxes=None):
    mask = np.zeros((120, 100), np.float32)
    for x0, y0, x1, y1 in boxes if mask_boxes is None else mask_boxes:
        mask[y0:y1, x0:x1] = 0.9
    found = Detections(np.array(boxes, np.float32).reshape(-1, 4),
                       np.linspace(0.9, 0.5, len(boxes), dtype=np.float32), mask)
    return lambda gray: found


def test_a_perfect_detector_leaves_nothing_on_either_set(tmp_path):
    out = validate_detector(_detector(LABEL), _dataset(tmp_path))
    assert (out["pages"], out["hard_pages"]) == (2, 1)
    assert out["text_left_pct"] == out["hard_text_left_pct"] == 0.0
    assert out["box_f1"] == out["hard_box_f1"] == 1.0
    assert out["erase_score"] == pytest.approx(99.99)


def test_a_detector_that_misses_part_of_the_letters_scores_what_is_left(tmp_path):
    # Mask on rows 25-29: rows 36-54 (19 of 30) are out of the erase step's reach.
    out = validate_detector(_detector(LABEL, mask_boxes=[(25, 25, 35, 30)]), _dataset(tmp_path))
    assert out["text_left_pct"] == pytest.approx(100 * 19 / 30, abs=0.001)
    assert out["erase_score"] == pytest.approx(100 - 100 * 19 / 30, abs=0.001)


def test_missing_text_on_the_hard_pages_alone_lowers_the_score(tmp_path):
    data = _dataset(tmp_path)
    hard_page = data / "synthetic" / "val" / "s0.png"
    gray = cv2.imread(str(hard_page), cv2.IMREAD_GRAYSCALE)
    gray[0, 0] = 0                                     # tells the hard page apart
    cv2.imwrite(str(hard_page), gray)
    # Real pages: rows 48-54 are left (7 of 30). Hard page: rows 36-54 (19 of 30).
    good, bad = (_detector(LABEL, mask_boxes=[(25, 25, 35, y1)]) for y1 in (42, 30))
    out = validate_detector(lambda g: (bad if g[0, 0] == 0 else good)(g), data)
    assert out["text_left_pct"] == pytest.approx(100 * 7 / 30, abs=0.001)
    assert out["hard_text_left_pct"] == pytest.approx(100 * 19 / 30, abs=0.001)
    assert out["erase_score"] == pytest.approx(100 - 100 * (7 * 19) ** 0.5 / 30, abs=0.001)


def test_erase_check_excuses_the_same_boxes(tmp_path, monkeypatch):
    from training.detection.evaluate import erase_check

    data = _dataset(tmp_path)
    found = _detector(LABEL, UNLABELLED)(None)
    monkeypatch.setattr(erase_check, "ctd_predictor",
                        lambda: lambda gray: (found.boxes, (found.mask > 0.5).astype(np.uint8)))
    hints = {name: PageHint(name, [UNLABELLED]) for name in ("r0", "r1")}
    plain = erase_check.erase_check(None, data, "val")
    excused = erase_check.erase_check(None, data, "val", hints=hints)
    assert (plain["box_precision"], excused["box_precision"]) == (0.5, 1.0)
    assert plain["stray_px_per_page"] > 500 and excused["stray_px_per_page"] == 0


def test_validate_command_passes_hints_on_and_names_the_best(tmp_path, monkeypatch, capsys):
    from training.detection.__main__ import main
    from training.detection.evaluate import validation
    from training.detection.train import loop
    from training.detection.train.hints import write_hints

    hints_file = tmp_path / "hints.jsonl"
    write_hints(hints_file, [PageHint("r0", [UNLABELLED])])
    scores, seen = iter([97.0, 99.0, 98.0]), []
    monkeypatch.setattr(loop, "load_model", lambda path, device: None)
    monkeypatch.setattr(validation, "validate_detector", lambda detect, data, **options:
                        seen.append(options["hints"]) or {"erase_score": next(scores)})
    assert main(["validate", "--checkpoints", "a.pt", "b.pt", "c.pt",
                 "--hints", str(hints_file)]) == 0
    assert json.loads(capsys.readouterr().out)["best"] == "b.pt"
    assert all(list(hints) == ["r0"] for hints in seen) and len(seen) == 3


def test_hints_excuse_unlabelled_text_in_boxes_and_erased_art(tmp_path):
    data = _dataset(tmp_path)
    detect = _detector(LABEL, UNLABELLED)
    plain = validate_detector(detect, data)
    assert plain["box_precision"] == 0.5 and plain["stray_px_per_page"] > 500
    hints = {name: PageHint(name, [UNLABELLED]) for name in ("r0", "r1")}
    excused = validate_detector(detect, data, hints=hints)
    assert excused["box_precision"] == 1.0 and excused["stray_px_per_page"] == 0
    assert excused["hard_box_precision"] == 0.5       # no hint for the hard page


def test_erasing_too_much_art_sinks_the_score(tmp_path, caplog):
    data = _dataset(tmp_path)
    detect = _detector(LABEL, UNLABELLED)
    assert validate_detector(detect, data, max_stray=10_000)["erase_score"] > 99
    assert "over the limit" not in caplog.text
    assert validate_detector(detect, data, max_stray=100)["erase_score"] < 0
    assert "over the limit" in caplog.text


def test_the_default_art_limit_is_tighter_with_hints(tmp_path, monkeypatch):
    from training.detection.evaluate import validation

    limits = []
    monkeypatch.setattr(validation, "erase_score",
                        lambda real, hard, max_stray: limits.append(max_stray) or 0.0)
    data = _dataset(tmp_path)
    validate_detector(_detector(LABEL), data)
    validate_detector(_detector(LABEL), data, hints={"r0": PageHint("r0", [UNLABELLED])})
    validate_detector(_detector(LABEL), data, max_stray=0.0)
    assert limits == [MAX_STRAY, MAX_STRAY_WITH_HINTS, 0.0]


def test_without_hard_pages_it_warns_and_uses_the_real_ones(tmp_path, caplog):
    out = validate_detector(_detector(LABEL), _dataset(tmp_path, hard=False), pages=1)
    assert out["pages"] == 1 and "hard_pages" not in out
    assert "No hard validation pages" in caplog.text


# --- score_in_pool -----------------------------------------------------------

def _setup(offset):
    _setup.offset = offset


def _add(item):
    if item == "boom":
        raise ValueError("bad page")
    return item + _setup.offset


def test_pool_gives_the_same_ordered_results_as_one_process_and_restores_threads():
    before = os.environ.get("OPENBLAS_NUM_THREADS")
    alone = list(score_in_pool(_add, range(60), workers=1, initializer=_setup, initargs=(5,)))
    pooled = list(score_in_pool(_add, range(60), workers=2, initializer=_setup, initargs=(5,)))
    assert alone == pooled == list(range(5, 65))
    assert os.environ.get("OPENBLAS_NUM_THREADS") == before


def test_pool_reads_only_a_little_ahead_of_the_scoring():
    read = []

    def items():
        for n in range(200):
            read.append(n)
            yield n

    results = score_in_pool(_add, items(), workers=1 + 1, initializer=_setup, initargs=(0,))
    first = next(results)
    # At most the waiting pages, the one being read and the one handed over.
    assert first == 0 and len(read) <= 2 * WAITING_PER_WORKER + 2
    assert list(results) == list(range(1, 200))


def test_pool_passes_on_a_failure_instead_of_hanging():
    outcome = []

    def run():
        items = [1, "boom", *range(100)]
        try:
            list(score_in_pool(_add, items, workers=2, initializer=_setup, initargs=(0,)))
        except ValueError as error:
            outcome.append(str(error))

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(60)
    assert outcome == ["bad page"]
