"""Unit tests: printed paragraphs, plain pages, skipped end pages, the det-v4 recipe (D10)."""

from __future__ import annotations

import json
import os
import random
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from training.detection.__main__ import _parser, main
from training.detection.dataset.automask import BACKGROUND, TEXT
from training.detection.dataset.ends import without_unlabelled_ends
from training.detection.dataset.export import PageRecord, read_gray, read_labels, write_image
from training.detection.synthetic import generate
from training.detection.synthetic.generate import (
    STYLES,
    SyntheticConfig,
    make_blank_synthetic_page,
    make_synthetic_set,
    place_paragraph,
    place_side_text,
    render_block,
)
from training.detection.synthetic.paper import blank_page
from training.detection.synthetic.recipes import RECIPES
from training.detection.synthetic.title_styles import TITLE_STYLES
from training.detection.train.data import training_records
from training.detection.train.hints import base_page_id

CHARS = "あいうえおかきくけこテストです右左!?ーっ"
CORPUS = ["あいうえおかきくけこ", "テストです"]
SETUP = Path(__file__).parents[2] / "training" / "runpod" / "setup.sh"


@pytest.fixture
def font(tmp_path, make_font):
    return make_font(tmp_path / "f" / "Test.ttf", CHARS, vertical=True)


def _page(value=250, shape=(1000, 700)):
    return (np.full(shape, value, np.uint8), np.full(shape, BACKGROUND, np.uint8),
            np.zeros(shape, bool))


def _record(index, side="R", boxes=(), book="Book"):
    name = f"{book}__{index:03d}_{side}"
    return PageRecord(id=name, image=f"images/{name}.png", mask=f"masks/{name}.png",
                      source="manga109", width=300, height=420, boxes=[list(b) for b in boxes],
                      texts=["テストです"] * len(boxes), box_status=["pass"] * len(boxes),
                      book=book, index=index, side=side)


def _export(root, records):
    folder = root / "manga109" / "train"
    for record in records:
        write_image(folder / record.image, np.full((420, 300), 250, np.uint8))
        write_image(folder / record.mask, np.full((420, 300), BACKGROUND, np.uint8))
    (folder / "labels.jsonl").write_text("".join(r.to_json() + "\n" for r in records),
                                         encoding="utf-8")


# --- Pages at the ends of a book ----------------------------------------------

def test_only_unlabelled_pages_at_a_books_ends_are_left_out():
    box = [(10, 10, 50, 50)]
    records = [_record(i, boxes=box if i == 1 else ()) for i in range(12)]
    kept = [r.index for r in without_unlabelled_ends(records, ends=3)]
    assert kept == [1, 3, 4, 5, 6, 7, 8]            # 1 has a box; 3-8 are inside the book
    assert len(without_unlabelled_ends(records, ends=0)) == 12


def test_each_book_has_its_own_ends():
    records = [_record(i, book="A") for i in range(3)] + [_record(i, book="B") for i in range(9)]
    kept = [(r.book, r.index) for r in without_unlabelled_ends(records, ends=2)]
    assert kept == [("B", i) for i in range(2, 7)]


def test_training_skips_real_end_pages_only_when_asked(tmp_path):
    _export(tmp_path, [_record(i, boxes=[(10, 10, 50, 50)] if i == 5 else ()) for i in range(11)])
    synthetic = tmp_path / "synthetic" / "train"
    synthetic.mkdir(parents=True)
    page = _record(0)
    page.source = "synthetic"
    (synthetic / "labels.jsonl").write_text(page.to_json() + "\n", encoding="utf-8")
    assert len(training_records(tmp_path)) == 12
    kept = [r for _, r in training_records(tmp_path, skip_unlabelled_ends=True)]
    assert [r.index for r in kept if r.source == "manga109"] == [4, 5, 6]
    assert sum(r.source == "synthetic" for r in kept) == 1


# --- Printed paragraphs -------------------------------------------------------

@pytest.mark.parametrize("seed", range(6))
def test_a_paragraph_has_several_labelled_lines(font, seed):
    gray, mask, occupied = _page()
    config = SyntheticConfig(paragraph_vertical_prob=0.0, paragraph_box_prob=0.0,
                             paragraph_lines=(4, 6), paragraph_chars=(8, 12),
                             paragraph_line_spacing=(1.6, 1.6))
    box, text = place_paragraph(gray, mask, occupied, CORPUS, [font], random.Random(seed), config)
    rows = (mask == TEXT).any(axis=1)
    lines = np.count_nonzero(np.diff(rows.astype(int)) == 1)
    assert lines >= 4 and len(text) > 3 * 8
    assert (gray[mask == TEXT] < 140).all() and (mask[gray < 55] == TEXT).all()
    assert occupied[box.y0:box.y1, box.x0:box.x1].all()


@pytest.mark.parametrize("colour,low,high", [("white", 240, 255), ("grey", 110, 200),
                                              ("black", 0, 40)])
def test_a_box_behind_a_paragraph_is_not_labelled(font, monkeypatch, colour, low, high):
    monkeypatch.setattr(generate, "_choose_backing", lambda rng, weights=(): colour)
    gray, mask, occupied = _page(value=70)
    config = SyntheticConfig(paragraph_box_prob=1.0)
    assert place_paragraph(gray, mask, occupied, CORPUS, [font], random.Random(1), config)
    backing = occupied & (mask != TEXT) & (cv2.dilate(mask, np.ones((5, 5))) != TEXT)
    assert backing.any() and low <= gray[backing].min() and gray[backing].max() <= high
    letters = gray[mask == TEXT].mean()
    assert abs(letters - gray[backing].mean()) > 80
    assert (gray[~occupied] == 70).all()


def test_a_paragraph_that_cannot_be_read_gets_a_white_box(font):
    gray, mask, occupied = _page(value=30)
    config = SyntheticConfig(paragraph_box_prob=0.0)
    assert place_paragraph(gray, mask, occupied, CORPUS, [font], random.Random(0), config)
    assert np.median(gray[occupied]) >= 240


def test_a_paragraph_loses_lines_until_it_fits(font):
    gray, mask, occupied = _page()
    occupied[:] = True
    occupied[300:400, 100:600] = False
    config = SyntheticConfig(paragraph_lines=(14, 14), paragraph_chars=(10, 10),
                             paragraph_font_px=(20, 20), paragraph_vertical_prob=0.0)
    box, _ = place_paragraph(gray, mask, occupied, CORPUS, [font], random.Random(0), config)
    assert box.y0 >= 300 and box.y1 <= 400
    occupied[:] = True
    assert place_paragraph(gray, mask, occupied, CORPUS, [font], random.Random(0), config) is None


def test_paragraphs_are_mostly_horizontal_and_in_text_fonts(font, monkeypatch, make_font,
                                                            tmp_path):
    comic = make_font(tmp_path / "c" / "Comic.ttf", CHARS, vertical=True)
    monkeypatch.setattr(generate, "font_style",
                        lambda path: "gothic" if path == font else "handwriting")
    drawn = []
    monkeypatch.setattr(generate, "render_block", lambda *a, **k: (
        drawn.append((a[1], k["vertical"])), render_block(*a, **k))[1])
    for seed in range(60):
        gray, mask, occupied = _page()
        place_paragraph(gray, mask, occupied, CORPUS, [comic, font], random.Random(seed),
                        SyntheticConfig(paragraph_lines=(2, 3)))
    assert {path for path, _ in drawn} == {font}
    vertical = np.mean([v for _, v in drawn])
    assert 0.1 < vertical < 0.4


def test_a_paragraph_without_a_box_keeps_off_drawn_lines(font, monkeypatch):
    busy = np.zeros((1000, 700), bool)
    busy[:600] = True
    monkeypatch.setattr(generate, "busy_map", lambda gray: busy)
    config = SyntheticConfig(paragraph_box_prob=0.0, paragraph_lines=(2, 3))
    for seed in range(8):
        gray, mask, occupied = _page()
        place_paragraph(gray, mask, occupied, CORPUS, [font], random.Random(seed), config)
        assert occupied.any() and busy[occupied].mean() <= config.note_max_busy


# --- Plain pages --------------------------------------------------------------

def test_text_on_a_plain_page_stays_inside_the_frame(font, monkeypatch):
    monkeypatch.setattr(generate, "blank_page", lambda shape, rng: (
        np.full(shape, 250, np.uint8), 120))
    config = SyntheticConfig(paragraphs=(3, 3), notes=(3, 3), lettering_prob=1.0,
                             lettering_font_px=(40, 60))
    for seed in range(12):
        _, mask, boxes, _ = make_blank_synthetic_page((1000, 700), CORPUS, [font],
                                                      random.Random(seed), config)
        ys, xs = np.nonzero(mask == TEXT)
        assert boxes and ys.min() >= 120 and ys.max() < 880
        assert xs.min() >= 120 and xs.max() < 580


def test_a_plain_page_can_hold_several_paragraphs_and_lettering(font, monkeypatch):
    calls = []
    for name in ("place_lettering", "place_paragraph"):
        original = getattr(generate, name)
        monkeypatch.setattr(generate, name, lambda *a, _n=name, _f=original: (
            calls.append(_n), _f(*a))[1])
    config = SyntheticConfig(blank_note_prob=0.0, paragraphs=(3, 3), lettering_prob=1.0)
    make_blank_synthetic_page((1000, 700), CORPUS, [font], random.Random(0), config)
    assert calls == ["place_paragraph"] * 3 + ["place_lettering"]


def test_paper_comes_in_white_grey_and_dark():
    greys = [np.median(blank_page((420, 300), random.Random(seed))[0]) for seed in range(60)]
    assert min(greys) <= 40 and max(greys) >= 240 and any(150 <= g <= 225 for g in greys)


def test_plain_paper_is_calm_inside_its_frame():
    framed = 0
    for seed in range(40):
        page, margin = blank_page((420, 300), random.Random(seed))
        framed += margin > 0
        inner = page[margin:420 - margin, margin:300 - margin]
        assert page.shape == (420, 300) and not generate.busy_map(inner).any()
    assert 0 < framed < 40


@pytest.mark.parametrize("notes,used", [(1.0, "place_note"), (0.0, "place_paragraph")])
def test_a_plain_page_holds_notes_or_print(font, monkeypatch, notes, used):
    calls = []
    for name in ("place_note", "place_paragraph"):
        original = getattr(generate, name)
        monkeypatch.setattr(generate, name, lambda *a, _n=name, _f=original: (
            calls.append(_n), _f(*a))[1])
    config = SyntheticConfig(blank_note_prob=notes)
    gray, mask, boxes, texts = make_blank_synthetic_page((1000, 700), CORPUS, [font],
                                                         random.Random(3), config)
    assert set(calls) == {used} and boxes and len(boxes) == len(texts)
    ys, xs = np.nonzero(mask == TEXT)
    inside = np.zeros(mask.shape, bool)
    for box in boxes:
        inside[box.y0:box.y1, box.x0:box.x1] = True
    assert inside[ys, xs].all() and len(ys)


def test_plain_pages_carry_no_labels_or_hints_of_a_real_page(font, tmp_path):
    _export(tmp_path, [_record(5, boxes=[(10, 10, 50, 50)])])
    config = SyntheticConfig(blank_page_prob=1.0)
    make_synthetic_set(tmp_path, tmp_path, 3, [font], config=config)
    for record in read_labels(tmp_path / "synthetic" / "train" / "labels.jsonl"):
        assert [10, 10, 50, 50] not in record.boxes and (record.width, record.height) == (300, 420)
        assert record.source == "synthetic" and base_page_id(record) != "Book__005_R"
        assert len(record.boxes) == len(record.texts) == len(record.box_status)
        assert read_gray(tmp_path / "synthetic" / "train" / record.image).shape == (420, 300)


def test_practice_pages_are_not_built_on_skipped_pages(font, tmp_path):
    _export(tmp_path, [_record(i, boxes=[(10, 10, 50, 50)] if i == 5 else ()) for i in range(11)])
    make_synthetic_set(tmp_path, tmp_path, 25, [font], skip_unlabelled_ends=True)
    records = read_labels(tmp_path / "synthetic" / "train" / "labels.jsonl")
    assert {r.index for r in records} == {4, 5, 6}


# --- The recipe ---------------------------------------------------------------

def test_the_new_kinds_are_off_unless_asked_for():
    config = SyntheticConfig()
    assert config.paragraph_prob == config.blank_page_prob == 0
    assert config.side_strip_weights == ()


def test_the_recipe_asks_for_everything_the_run_is_about():
    """A share lost here would waste a whole pod run without any error."""
    recipe = RECIPES["det-v4"]
    assert recipe.note_prob >= 0.3 and recipe.lettering_prob >= 0.3
    assert recipe.paragraph_prob >= 0.1 and recipe.side_text_prob >= 0.1
    assert 0.05 <= recipe.blank_page_prob <= 0.15
    assert recipe.lettering_font_px == (100, 300)
    assert recipe.note_paragraph_lines[1] >= 14
    weights = dict(zip(STYLES, recipe.lettering_style_weights, strict=True))
    assert weights["shadow"] == max(weights[s] for s in TITLE_STYLES) >= 0.2


def test_strip_weights_pick_the_strip(font):
    for weights, low, high in (((0.0, 1.0, 0.0), 110, 200), ((0.0, 0.0, 1.0), 0, 40)):
        gray, mask, occupied = _page()
        config = SyntheticConfig(side_strip_prob=1.0, side_strip_weights=weights)
        assert place_side_text(gray, mask, occupied, CORPUS, [font], random.Random(2), config)
        strip = np.median(gray[occupied & (mask != TEXT)])
        assert low <= strip <= high


def test_the_det_v4_recipe_makes_pages_with_every_new_kind(font, monkeypatch, tmp_path):
    seen = set()
    for name in ("place_note", "place_paragraph", "place_lettering", "place_side_text"):
        original = getattr(generate, name)

        def spy(*args, _name=name, _original=original):
            placed = _original(*args)
            if placed:
                seen.add(_name)
            return placed
        monkeypatch.setattr(generate, name, spy)
    records = [_record(i, boxes=[(10, 10, 50, 50)]) for i in range(3)]
    for record in records:
        record.width, record.height = 700, 1000
    _export(tmp_path, records)
    folder = tmp_path / "manga109" / "train"
    for record in records:
        write_image(folder / record.image, np.full((1000, 700), 250, np.uint8))
        write_image(folder / record.mask, np.full((1000, 700), BACKGROUND, np.uint8))
    recipe = RECIPES["det-v4"]
    assert len(recipe.style_weights) <= len(STYLES) >= len(recipe.lettering_style_weights)
    assert make_synthetic_set(tmp_path, tmp_path, 25, [font], config=recipe) > 25
    assert seen == {"place_note", "place_paragraph", "place_lettering", "place_side_text"}


def test_cli_uses_the_recipe_and_refuses_to_mix_it(monkeypatch, tmp_path, font, capsys):
    calls = []
    monkeypatch.setattr(generate, "make_synthetic_set", lambda *a, **k: calls.append(k) or 0)
    base = ["synthetic", "--out", str(tmp_path), "--font-dir", str(font.parent), "--count", "1"]
    assert main([*base, "--recipe", "det-v4", "--skip-unlabelled-ends"]) == 0
    assert calls[0]["config"] == RECIPES["det-v4"] and calls[0]["skip_unlabelled_ends"]
    assert main(base) == 0 and not calls[1]["skip_unlabelled_ends"]
    assert main([*base, "--recipe", "nope"]) == 2
    assert main([*base, "--recipe", "det-v4", "--note-prob", "0.5"]) == 2
    assert len(calls) == 2 and "can't be combined" in capsys.readouterr().err


def _run_setup(tmp_path, *, val_pages=False, **options):
    """Run setup.sh with a stand-in Python that only records its arguments."""
    venv, data = tmp_path / "venv" / "bin", tmp_path / "data"
    venv.mkdir(parents=True)
    (data / "manga109" / "train").mkdir(parents=True)
    (data / "manga109" / "train" / "labels.jsonl").touch()
    (tmp_path / "hints.jsonl").touch()
    if val_pages:
        (data / "manga109" / "val").mkdir(parents=True)
        (data / "manga109" / "val" / "labels.jsonl").touch()
    log = tmp_path / "log.txt"
    for name in ("python", "pip"):
        (venv / name).write_text(f'#!/bin/sh\necho "$@" >> "{log}"\n')
        (venv / name).chmod(0o755)
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "VENV": str(venv.parent),
           "DATA": str(data), **options}
    done = subprocess.run(["bash", str(SETUP)], env=env, capture_output=True, text=True,
                          check=False)
    return done, log.read_text() if log.exists() else ""


def test_the_pod_setup_makes_det_v4_pages(tmp_path):
    done, log = _run_setup(tmp_path, PRESET="det-v4", HINTS=str(tmp_path / "hints.jsonl"))
    assert done.returncode == 0, done.stderr
    line = next(x for x in log.splitlines() if " synthetic " in x)
    assert "--count 26000" in line and "--recipe det-v4 --skip-unlabelled-ends" in line
    assert "--hints" in line
    command = done.stdout.split("Train with: ")[1].split(" -m training.detection ")[1].split()
    args = _parser().parse_args(command)            # the printed command is a valid one
    assert args.skip_unlabelled_ends and args.crop == 896 and args.run.name == "det-v4"
    assert args.hints == tmp_path / "hints.jsonl" and args.init_from.parent.name == "det-v3"


def test_the_pod_setup_makes_hard_validation_pages_and_picks_by_the_erase_score(tmp_path):
    done, log = _run_setup(tmp_path, val_pages=True, PRESET="det-v4",
                           HINTS=str(tmp_path / "hints.jsonl"),
                           VAL_HINTS=str(tmp_path / "hints.jsonl"))
    assert done.returncode == 0, done.stderr
    line = next(x for x in log.splitlines() if "--split val" in x)
    assert "--count 600" in line and "--recipe det-v4" in line
    assert f"--hints {tmp_path / 'hints.jsonl'}" in line
    command = done.stdout.split("Train with: ")[1].split(" -m training.detection ")[1].split()
    args = _parser().parse_args(command)
    assert args.select_by == "erase_score" and args.val_pages is None      # every page
    assert args.val_hints == tmp_path / "hints.jsonl"


def test_the_pod_setup_stops_on_a_missing_validation_hints_file(tmp_path):
    done, _ = _run_setup(tmp_path, val_pages=True, PRESET="det-v4",
                         HINTS=str(tmp_path / "hints.jsonl"), VAL_HINTS="/nowhere.jsonl")
    assert done.returncode == 1 and "/nowhere.jsonl" in done.stderr


def test_the_pod_setup_refuses_det_v4_without_hints(tmp_path):
    done, log = _run_setup(tmp_path, PRESET="det-v4")
    assert done.returncode == 1 and "needs HINTS" in done.stderr and not log


def test_the_pod_setup_keeps_the_older_preset(tmp_path):
    done, log = _run_setup(tmp_path, PRESET="det-v3", HINTS=str(tmp_path / "hints.jsonl"))
    line = next(x for x in log.splitlines() if " synthetic " in x)
    assert done.returncode == 0 and "--count 20000" in line and "--recipe" not in line


def test_train_cli_passes_the_skip_option_on(monkeypatch, tmp_path):
    loop = pytest.importorskip("training.detection.train.loop")
    configs = []
    monkeypatch.setattr(loop, "train", lambda config: configs.append(config) or {})
    base = ["train", "--run", str(tmp_path / "run"), "--data", str(tmp_path)]
    assert main([*base, "--skip-unlabelled-ends", "--crop", "896"]) == 0 and main(base) == 0
    assert [c.skip_unlabelled_ends for c in configs] == [True, False]
    assert configs[0].augment.crop == 896 and json.dumps(configs[0].hints) == "null"


@pytest.mark.parametrize("skip,pages", [(False, 11), (True, 3)])
def test_a_training_run_leaves_the_pages_out(monkeypatch, tmp_path, skip, pages):
    loop = pytest.importorskip("training.detection.train.loop")
    _export(tmp_path, [_record(i, boxes=[(10, 10, 50, 50)] if i == 5 else ()) for i in range(11)])
    loaded = []

    class Enough(Exception):
        """Stops the run once its pages are known."""

    def dataset(items, *args, **kwargs):
        loaded.extend(items)
        raise Enough

    monkeypatch.setattr(loop, "PageDataset", dataset)
    config = loop.TrainConfig(data_dir=str(tmp_path), run_dir=str(tmp_path / "run"),
                              device="cpu", skip_unlabelled_ends=skip)
    with pytest.raises(Enough):
        loop.train(config)
    assert len(loaded) == pages
