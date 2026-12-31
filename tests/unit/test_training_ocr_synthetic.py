"""Unit tests: drawn text blocks for OCR training (D13)."""

from __future__ import annotations

import bz2
import gzip
import json
import random

import cv2
import numpy as np
import pytest

from training.detection.dataset.export import PageRecord
from training.detection.dataset.manga109 import Box
from training.ocr.__main__ import main
from training.ocr.dataset.labels import normalize_label
from training.ocr.dataset.packs import read_pack
from training.ocr.synthetic import corpus as corpus_module
from training.ocr.synthetic import fonts as fonts_module
from training.ocr.synthetic import generate, render
from training.ocr.synthetic.corpus import (
    Corpus,
    build_corpus,
    common_kanji,
    read_aozora,
    read_labels,
    sentences,
    to_manga,
)
from training.ocr.synthetic.generate import (
    ArtPatches,
    BlockConfig,
    BlockMaker,
    write_packs,
)
from training.ocr.synthetic.render import (
    CannotDrawError,
    Look,
    break_lines,
    drawable_chars,
    render_text,
    to_cells,
    usable_chars,
)

CHARS = "あいうえおかきくけこさしすせそはがのっ日本語車猫！？!?…―〜、。「」0123456789０１２"


@pytest.fixture
def font(tmp_path, make_font):
    return make_font(tmp_path / "f" / "NotoSansJP.ttf", CHARS)


@pytest.fixture
def rng():
    return random.Random(0)


# --- corpus -----------------------------------------------------------------------------

def _work(text, spelling="新字新仮名", work="なし", person="なし"):
    return {"text": text, "meta": {"文字遣い種別": spelling, "作品著作権フラグ": work,
                                   "人物著作権フラグ": person}}


def test_read_aozora_skips_old_spelling_and_works_still_in_copyright(tmp_path):
    path = tmp_path / "a.jsonl.gz"
    works = [_work("よい"), _work("旧い", spelling="旧字旧仮名"), _work("権利", work="あり"),
             _work("訳者", person="あり")]
    with gzip.open(path, "wt", encoding="utf-8") as file:
        file.writelines(json.dumps(w, ensure_ascii=False) + "\n" for w in works)
    assert list(read_aozora(path)) == ["よい"]


def test_read_labels_uses_only_kept_blocks(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text("".join(json.dumps({"text": t, "verdict": v}) + "\n" for t, v in
                            [("a", "keep"), ("b", "drop"), ("c", "review")]), encoding="utf-8")
    assert read_labels(path) == ["a"]


def test_sentences_are_split_unquoted_and_normalized():
    text = "「おはよう。」\n　猫がいる！　漢字\n" + "あ" * 61 + "\nそう……？"
    assert sentences(text) == ["おはよう。", "猫がいる!", "そう…?"]


def test_common_kanji_is_jis_level_one():
    kanji = common_kanji()
    assert len(kanji) == 2965
    assert "猫" in kanji and "あ" not in kanji


def test_build_corpus_finds_sentences_for_rare_characters_only():
    labels = ["あいう"] * 60 + ["猫"]
    drawable = frozenset("あいう猫犬")
    corpus = build_corpus(labels, {"aozora": ["猫あ。\n犬い\nあい\nあ龍"]}, drawable | {"。"},
                          max_lines=2)
    assert corpus.charset == drawable
    assert set(corpus.rare) == {"猫", "犬"}      # あいう are common in the labels.
    assert corpus.rare["犬"] == ["犬い"]
    assert corpus.rare["猫"] == []               # Its only sentence has 。, not in the charset.
    assert sorted(corpus.lines["aozora"]) == ["あい", "犬い"]   # 龍 can't be drawn.
    assert corpus.lengths == [3] * 60 + [1]


def test_build_corpus_is_the_same_with_worker_processes(monkeypatch):
    monkeypatch.setattr(corpus_module, "_CHUNK_DOCS", 2)
    texts = [f"あ{'い' * n}" for n in range(1, 12)]
    one, two = (build_corpus(["あい"], {"t": iter(texts)}, frozenset("あい"), workers=n)
                for n in (1, 2))
    assert one == two
    assert len(one.lines["t"]) == 11


def test_corpus_survives_saving(tmp_path):
    corpus = Corpus({"aozora": ["猫"]}, {"猫": ["猫"]}, [1], frozenset("猫 "))
    corpus.save(tmp_path / "x" / "corpus.json")
    assert Corpus.load(tmp_path / "x" / "corpus.json") == corpus


def test_to_manga_keeps_the_needed_character_and_the_length():
    sentence = "昔々そのまた昔、あるところに一匹の猫がいたのだそうです、とさ。"
    for seed in range(300):
        text = to_manga(sentence, 5, random.Random(seed), "猫")
        assert "猫" in text
        assert len(text) <= 5 * 1.4 + 3          # Phrases may overshoot; endings add up to 2.
        assert text == normalize_label(text)


def test_to_manga_never_adds_an_exclamation_to_a_cut_word():
    ends = {to_manga("あいうえおかきくけこ", 4, random.Random(s))[4:] for s in range(100)}
    assert ends == {"", "…"}


# --- drawing ----------------------------------------------------------------------------

def test_cells_put_double_marks_and_numbers_side_by_side_only_when_vertical(rng):
    chars = frozenset(CHARS)
    vertical = [to_cells("あ!?12", chars, True, rng) for _ in range(40)]
    assert any([c.text for c in cells if c.pair] == ["!?", "12"] for cells in vertical)
    assert any(not cell.pair for cells in vertical for cell in cells[1:])
    assert not any(c.pair for _ in range(40) for c in to_cells("あ!?12", chars, False, rng))


def test_cells_show_every_character_of_the_label(rng):
    chars = frozenset(CHARS)
    for _ in range(50):
        shown = "".join(cell.text for cell in to_cells("あ…12!?―い", chars, True, rng))
        assert normalize_label(shown) == "あ…12!?―い"


def test_cells_refuse_a_character_the_font_lacks(rng):
    with pytest.raises(CannotDrawError):
        to_cells("あ龍", frozenset(CHARS), True, rng)


def test_a_mark_that_would_lie_across_a_column_is_not_used(tmp_path, make_font, rng):
    # The test font's glyphs are bars 700 high; the later the character, the wider.
    path = make_font(tmp_path / "KleeOne-Regular.ttf", CHARS + "ー")
    assert "ー" not in usable_chars(path, vertical=True)
    assert "ー" in usable_chars(path, vertical=False)
    with pytest.raises(CannotDrawError):
        render_text("あー", 1, Look(path, 20, vertical=True), rng)
    render_text("あー", 1, Look(path, 20, vertical=False), rng)


def test_an_old_kanji_drawn_like_the_new_one_is_not_used(tmp_path, make_font):
    from fontTools.ttLib import TTFont

    path = make_font(tmp_path / "A.ttf", "あ剥剝")
    assert "剝" in usable_chars(path, vertical=False)
    with TTFont(str(path)) as opened:
        opened["glyf"][opened.getBestCmap()[ord("剝")]] = opened["glyf"][
            opened.getBestCmap()[ord("剥")]]
        opened.save(str(tmp_path / "B.ttf"))
    assert "剝" not in usable_chars(tmp_path / "B.ttf", vertical=False)


def test_faulty_arrows_of_one_font_are_not_used(tmp_path, make_font):
    faulty = make_font(tmp_path / "SlacksideOne-Regular.ttf", "あ↑↓⇒")
    other = make_font(tmp_path / "Other.ttf", "あ↑↓⇒")
    assert usable_chars(faulty, vertical=True) == set("あ↑")
    assert usable_chars(other, vertical=True) == set("あ↑↓⇒")


@pytest.mark.parametrize("vertical", [True, False])
def test_an_arrow_is_not_turned_with_the_column(font, vertical, rng):
    glyphs = render._place([[render.Cell("↑"), render.Cell("あ")]],
                           Look(font, 20, vertical=vertical), rng)
    drawn = {glyph.text: glyph.direction for glyph in glyphs}
    assert drawn["↑"] == "ltr"
    assert drawn["あ"] == ("ttb" if vertical else "ltr")


def test_a_three_digit_number_is_not_split_into_a_pair(rng):
    chars = frozenset(CHARS)
    assert not any(c.pair for _ in range(40) for c in to_cells("あ100", chars, True, rng))


def test_ink_never_touches_the_edge_of_a_block(corpus, font, rng, monkeypatch):
    monkeypatch.setattr(generate, "_draw_border", lambda *_: None)
    maker = BlockMaker(corpus, [font], config=BlockConfig(background_weights=(0, 0, 1, 0)))
    monkeypatch.setattr(maker, "_scan", lambda image, _: image)
    for _ in range(150):
        image = maker.make(rng).image
        edge = np.concatenate([image[:3].ravel(), image[-3:].ravel(),
                               image[:, :3].ravel(), image[:, -3:].ravel()])
        assert np.ptp(edge) == 0 and np.ptp(image) > 100


def test_drawable_chars_leaves_out_empty_glyphs(tmp_path, make_font):
    from fontTools.ttLib import TTFont
    from fontTools.ttLib.tables._g_l_y_f import Glyph

    path = make_font(tmp_path / "E.ttf", "あい")
    with TTFont(str(path)) as opened:
        opened["glyf"][opened.getBestCmap()[ord("い")]] = Glyph()
        opened.save(str(tmp_path / "F.ttf"))
    assert {"あ", "い"} <= drawable_chars(path)
    assert "い" not in drawable_chars(tmp_path / "F.ttf")


def test_break_lines_loses_nothing_and_follows_the_line_rules():
    text = "あっ、「日本」のねこがOH MYといって…1234!!さけんだ"
    broken = 0
    for seed in range(300):
        lines = break_lines(text, 5, random.Random(seed))
        assert "".join(lines) == text
        assert not any(line[0] in "っ、…!」 " for line in lines[1:])
        assert not any(line[-1] in "「 " for line in lines[:-1])
        assert not any("12" in line and "1234" not in line for line in lines)
        broken += len(lines) > 1
    assert broken > 250


def test_break_lines_prefers_phrase_starts():
    counts = sum(break_lines("あいう猫えおか", 2, random.Random(s))[-1] == "猫えおか"
                 for s in range(100))
    assert counts > 80


def test_vertical_text_is_tall_and_horizontal_text_is_wide(font, rng):
    tall, _ = render_text("あいうえお", 1, Look(font, 20, vertical=True), rng)
    wide, _ = render_text("あいうえお", 1, Look(font, 20, vertical=False), rng)
    assert tall.shape[0] > 3 * tall.shape[1]
    assert wide.shape[1] > 3 * wide.shape[0]


def test_columns_run_from_right_to_left(font, monkeypatch, rng):
    monkeypatch.setattr("training.ocr.synthetic.render.break_lines", lambda *_: ["あいう", "か"])
    fill, _ = render_text("あいうか", 2, Look(font, 20, vertical=True), rng)
    lowest = fill[-3:].sum(axis=0)               # Only the first, longer line reaches here.
    middle = fill.shape[1] // 2
    assert lowest[middle:].sum() > 0 and lowest[:middle].sum() == 0


def test_furigana_is_drawn_only_beside_kanji(font):
    def width(text, share):
        return render_text(text, 1, Look(font, 20, furigana=share), random.Random(1))[0].shape[1]

    assert width("日本語", 1.0) > width("日本語", 0.0) + 5
    assert width("あいう", 1.0) == width("あいう", 0.0)


def test_outline_covers_the_letters(font, rng):
    fill, inked = render_text("あい", 1, Look(font, 20, outline=0.15), rng)
    assert (inked >= fill - 1e-6).all()
    assert inked.sum() > fill.sum()


# --- blocks and packs -------------------------------------------------------------------

@pytest.fixture
def corpus():
    lines = {"manga109": ["あいう!?", "猫…"], "aozora": ["日本語がある、あいうえお。"],
             "tatoeba": ["車があい。"]}
    return Corpus(lines, {"車": ["車があい。"], "猫": []}, [3, 6, 12], frozenset(CHARS))


def test_every_source_background_and_direction_is_drawn(corpus, font, rng):
    maker = BlockMaker(corpus, [font])
    blocks = [maker.make(rng) for _ in range(250)]
    assert {b.source for b in blocks} == {"manga109", "aozora", "tatoeba", "rare"}
    assert {b.background for b in blocks} == {"bubble", "tone", "black"}   # No art was given.
    assert {b.vertical for b in blocks} == {True, False}
    for block in blocks:
        assert block.image.dtype == np.uint8 and block.image.ndim == 2
        assert int(block.image.max()) - int(block.image.min()) > 60     # The text is visible.
        assert block.text


def test_a_rare_character_without_a_sentence_is_put_into_one(corpus, font, rng):
    maker = BlockMaker(corpus, [font], config=BlockConfig(source_weights=(("rare", 1.0),)))
    texts = [maker.pick_text(rng)[0] for _ in range(60)]
    assert all("猫" in text or "車" in text for text in texts)
    assert any("猫" in text and len(text) > 1 for text in texts)


def test_a_font_is_only_used_for_text_it_can_draw(tmp_path, make_font, corpus, rng):
    kana = make_font(tmp_path / "Yomogi-Regular.ttf", "あい")
    full = make_font(tmp_path / "KleeOne-Regular.ttf", "あい猫")
    maker = BlockMaker(corpus, [kana, full])
    assert {maker.pick_fonts("あ猫", True, rng)[1] for _ in range(40)} == {full}
    assert {maker.pick_fonts("あい", True, rng)[1] for _ in range(40)} == {kana, full}
    with pytest.raises(CannotDrawError):
        maker.pick_fonts("龍", True, rng)


def test_art_never_holds_text_labelled_or_not(tmp_path, rng):
    page = np.random.default_rng(0).integers(0, 100, (300, 400), np.uint8)
    page[100:200, 100:300] = page[220:260, 20:200] = 255
    cv2.imwrite(str(tmp_path / "p.png"), page)
    record = PageRecord("p", "p.png", "", "t", 400, 300, [[100, 100, 300, 200]], ["あ"])
    unhinted = PageRecord("q", "missing.png", "", "t", 400, 300, [[0, 0, 9, 9]], ["あ"])
    contents = PageRecord("c", "missing.png", "", "t", 400, 300)    # No label at all.
    unlabelled = {"p": [[20, 220, 200, 260]], "c": []}
    art = ArtPatches(tmp_path, [record, unhinted, contents], unlabelled)
    patches = [p for _ in range(100) if (p := art.pick(40, 50, rng)) is not None]
    assert len(patches) > 50
    assert all(p.shape == (40, 50) and p.max() < 255 for p in patches)
    assert art.pick(400, 50, rng) is None       # Larger than the page.


def test_art_stays_away_from_the_page_numbers(tmp_path, rng):
    page = np.random.default_rng(0).integers(0, 100, (300, 400), np.uint8)
    page[:18] = page[-18:] = 255
    cv2.imwrite(str(tmp_path / "p.png"), page)
    record = PageRecord("p", "p.png", "", "t", 400, 300, [[0, 100, 9, 109]], ["あ"])
    art = ArtPatches(tmp_path, [record], {"p": []})
    patches = [p for _ in range(300) if (p := art.pick(200, 50, rng)) is not None]
    assert len(patches) > 200 and all(p.max() < 255 for p in patches)
    assert art.pick(264, 50, rng) is None      # Fits the page, but not between its edges.


def _files(folder):
    return {p.name: p.read_bytes() for p in folder.iterdir()}


def test_packs_resume_and_do_not_depend_on_the_worker_count(tmp_path, corpus, font, monkeypatch):
    monkeypatch.setattr(generate, "PACK_BLOCKS", 4)
    maker = BlockMaker(corpus, [font])
    one, two = tmp_path / "one", tmp_path / "two"
    assert write_packs(maker, one, 10, seed=3)["vertical"] > 0
    whole = _files(one)
    assert sorted(whole) == [f"000{n}.{ext}" for n in range(3) for ext in ("jsonl", "tar")
                             ] + ["run.txt"]
    write_packs(maker, two, 10, seed=3, workers=2)
    assert _files(two) == whole
    # Stopped between a pack's two files: only that pack is made again.
    (one / "0001.jsonl").unlink()
    (one / "0001.tar").write_bytes(b"cut")
    assert write_packs(maker, one, 10, seed=3).total() == 4 * 4 + sum(
        json.loads(line)["furigana"] for line in whole["0001.jsonl"].splitlines())
    assert _files(one) == whole
    # A larger count completes the short last pack; other settings are refused.
    write_packs(maker, one, 12, seed=3)
    entries = [entry for n in range(3) for _, entry in read_pack(one, n)]
    assert len(entries) == 12
    with pytest.raises(ValueError, match="other settings"):
        write_packs(maker, one, 12, seed=4)
    record = PageRecord("p", "p.png", "", "t", 90, 90, [[0, 0, 9, 9]], ["あ"])
    with pytest.raises(ValueError, match="other settings"):
        write_packs(BlockMaker(corpus, [font], ArtPatches(tmp_path, [record], {"p": []})),
                    one, 12, seed=3)
    (one / "run.txt").unlink()
    with pytest.raises(ValueError, match="unknown settings"):
        write_packs(maker, one, 12, seed=3)


def test_corpus_and_draw_from_the_command_line(tmp_path, font, monkeypatch, capsys):
    seen = []
    monkeypatch.setattr("training.detection.dataset.sfx.read_sfx_boxes",
                        lambda release, books: seen.append((release, books)) or {
                            "p": [Box(5, 6, 7, 8)]})
    real = generate.ArtPatches
    monkeypatch.setattr(generate, "ArtPatches",
                        lambda *args: seen.append(args[2]) or real(*args))
    monkeypatch.setattr(fonts_module, "download_ocr_fonts", lambda: [font])
    out, data = tmp_path / "out", tmp_path / "data"
    root = data / "manga109" / "train"
    root.mkdir(parents=True)
    out.mkdir()
    cv2.imwrite(str(root / "p.png"),
                np.random.default_rng(0).integers(0, 255, (600, 600), np.uint8))
    record = PageRecord("p", "p.png", "", "t", 600, 600, [[0, 0, 20, 20]], ["あ"])
    (root / "labels.jsonl").write_text(record.to_json() + "\n", encoding="utf-8")
    (out / "train.jsonl").write_text(
        json.dumps({"text": "あいうのがく。", "verdict": "keep"}) + "\n", encoding="utf-8")
    aozora, tatoeba = tmp_path / "a.gz", tmp_path / "t.bz2"
    with gzip.open(aozora, "wt", encoding="utf-8") as file:
        file.write(json.dumps(_work("日本語の車。")) + "\n")
    with bz2.open(tatoeba, "wt", encoding="utf-8") as file:
        file.write("1\tjpn\t猫がいく。\n")
    hints = tmp_path / "hints.jsonl"
    hints.write_text(json.dumps({"id": "p", "ignore": [[1, 2, 3, 4]]}) + "\n")
    draw = ["draw", "--hints", str(hints), "--sfx", str(tmp_path / "coo"),
            "--out", str(out), "--data", str(data),
            "--packs", str(tmp_path / "packs"), "--count", "20", "--workers", "1"]
    assert main(draw) == 1
    assert "corpus.json" in capsys.readouterr().err
    assert main(["corpus", "--out", str(out), "--aozora", str(aozora),
                 "--tatoeba", str(tatoeba), "--workers", "1"]) == 0
    assert "tatoeba: 1 sentences" in capsys.readouterr().out
    assert main(draw) == 0
    assert seen == [(tmp_path / "coo", {""}), {"p": [[1, 2, 3, 4], (5, 6, 7, 8)]}]
    blocks = list(read_pack(tmp_path / "packs", 0))
    assert len(blocks) == 20
    assert all(image.ndim == 2 and entry["text"] for image, entry in blocks)
