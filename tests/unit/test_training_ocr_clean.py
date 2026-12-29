"""Unit tests: OCR label spelling, block cleaning and the MangaOCR reading pass (D13)."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from training.detection.dataset.export import PageRecord
from training.ocr.__main__ import main
from training.ocr.dataset import reader
from training.ocr.dataset.clean import apply_decisions, clean_page, summarize
from training.ocr.dataset.labels import edit_distance, normalize_label, spoken


def _page(texts, boxes=None, pid="B__000_R"):
    boxes = boxes or [[10 + 60 * i, 10, 60 + 60 * i, 110] for i in range(len(texts))]
    return PageRecord(id=pid, image=f"images/{pid}.png", mask="", source="manga109", width=400,
                      height=300, boxes=boxes, texts=texts, box_status=["pass"] * len(texts),
                      book="B", index=0, side="R")


@pytest.mark.parametrize(("raw", "expected"), [
    ("でも･･･", "でも…"), ("でも・・・", "でも…"), ("でも......", "でも…"), ("でも……", "でも…"),
    ("ま‥", "ま…"), ("ジョン･スミス", "ジョン・スミス"), ("3.5", "3.5"),
    ("だから――――", "だから―"), ("だから──", "だから―"), ("あーー", "あーー"),
    ("ひどい～〰", "ひどい〜〜"), ("ひどい~", "ひどい〜"),
    ("ＡＢ１２！？", "AB12!?"), ("なに‼", "なに!!"),
    ("こらっ\nこのやろ", "こらっこのやろ"), ("え\u3000なに", "えなに"),
    ("PLEASE  RETURN", "PLEASE RETURN"), ("あ゛あ", "あ゛あ"), ("うﾞ", "う゛"),
    ("あ゜", "あ゜"), ("あ\u3099", "あ゛"), ("・\u3000・", "…"), ("わ――っ", "わーっ"),
    ("なに！\n！", "なに!!"), ("え？ ２人とも", "え?2人とも"), ("Act 13", "Act 13"),
    ("OH！ MY", "OH! MY"),
    ("ｶﾞ", "ガ"), ("か\u3099", "が"), ("〝光〟", '"光"'), ("♥", "♡"), ("  ", ""),
])
def test_normalize_label(raw, expected):
    assert normalize_label(raw) == expected
    assert normalize_label(expected) == expected


def test_spoken_and_edit_distance():
    assert spoken("ＯＫー！ だよ…") == "OKだよ"
    assert edit_distance("かきく", "かく") == 1
    assert edit_distance("", "abc") == 3
    assert edit_distance("abc", "abc") == 0


def test_misread_block_is_kept_as_hard():
    block, = clean_page(_page(["想像図"]), ["複機の"])
    assert (block.verdict, block.hard, block.reasons) == ("keep", True, [])


def test_faulty_blocks_are_dropped():
    boxes = [[0, 0, 50, 100], [0, 0, 50, 100], [100, 0, 105, 80], [200, 0, 220, 20], [0, 0, 9, 9]]
    blocks = clean_page(_page(["はい", "はい", "うん", "とてもながいせりふです", " "], boxes))
    assert [b.verdict for b in blocks] == ["keep", "drop", "drop", "drop", "drop"]
    assert [b.reasons for b in blocks[1:]] == [["duplicate"], ["too_small"], ["too_small"],
                                               ["empty"]]


def test_dots_in_a_small_box_are_not_too_small():
    block, = clean_page(_page(["・・・・・・・・・"], [[0, 0, 15, 35]]))
    assert block.verdict == "keep"


def test_same_box_with_two_texts_goes_to_review():
    blocks = clean_page(_page(["はい", "いいえ"], [[0, 0, 50, 100]] * 2))
    assert [b.verdict for b in blocks] == ["review", "review"]


def test_swapped_and_partial_labels_go_to_review():
    texts = ["おはようございます", "また明日ね", "うん", "これは長いせりふです"]
    reads = ["また明日ね", "また明日ね", "うんわかったよ", "これは"]
    blocks = clean_page(_page(texts), reads)
    assert [b.reasons for b in blocks] == [
        ["reads_as_another_block"], [], ["label_shorter_than_text"], ["label_longer_than_text"]]


@pytest.mark.parametrize(("label", "read", "verdict"), [
    ("今度はまじめに作るのよ", "今度はまじぬに作るのよモデルが", "review"),  # one character misread
    ("モデルが今度はまじめに作るのよ", "今度はまじぬに作るのよ", "review"),
    ("今度はまじめに作るのよ", "ぜんぜんちがうせりふをよんでいるだけ", "keep"),
    ("あ", "あいうえお", "keep"),  # too short to tell
])
def test_near_match_with_extra_text(label, read, verdict):
    block, = clean_page(_page([label]), [read])
    assert block.verdict == verdict


def test_clean_page_rejects_wrong_number_of_reads():
    with pytest.raises(ValueError, match="B__000_R"):
        clean_page(_page(["はい"]), [])


def test_decisions_fix_text_and_reject_unknown_blocks():
    blocks = clean_page(_page(["うん", "はい"]), ["うんわかったよ", "はい"])
    assert apply_decisions(blocks, {"B__000_R#0": {"verdict": "keep", "text": "うん わかったよ"}})
    assert (blocks[0].verdict, blocks[0].text) == ("keep", "うんわかったよ")
    assert (blocks[0].error, blocks[0].hard) == (0.0, False)  # not the old label's
    assert summarize(blocks)["verdicts"] == {"keep": 2}
    with pytest.raises(ValueError, match="nope"):
        apply_decisions(blocks, {"nope#0": {"verdict": "keep"}})
    with pytest.raises(ValueError):
        apply_decisions(blocks, {"B__000_R#0": {"verdict": "maybe"}})
    with pytest.raises(ValueError, match="without text"):
        apply_decisions(blocks, {"B__000_R#0": {"verdict": "keep", "text": " "}})


def test_three_texts_on_one_box_are_reported_once_each():
    blocks = clean_page(_page([" ", "はい", "いいえ", "うん"], [[0, 0, 50, 100]] * 4))
    assert [b.verdict for b in blocks] == ["drop", "review", "review", "review"]
    assert [b.reasons for b in blocks[1:]] == [["same_box_other_text"]] * 3


def test_finished_pages_survives_a_cut_anywhere(tmp_path):
    lines = [json.dumps({"page": p, "reads": ["はい"]}, ensure_ascii=False) + "\n" for p in "ab"]
    first, both = lines[0].encode(), "".join(lines).encode()
    path = tmp_path / "reads.jsonl"
    for cut in range(len(both) + 1):
        path.write_bytes(both[:cut])
        pages = {"a", "b"} if cut == len(both) else {"a"} if cut >= len(first) else set()
        assert reader.finished_pages(path) == pages
        assert path.read_bytes() == (both if len(pages) == 2 else first if pages else b"")


def test_read_sorted_keeps_input_order(monkeypatch):
    monkeypatch.setattr(reader, "BATCH", 2)
    limits = []

    def fake(crops, limit):
        limits.append(limit)
        return [f"t {int(c[0, 0])}" for c in crops]

    crops = np.arange(4, dtype=np.uint8)[:, None, None] * np.ones((1, 2, 2), np.uint8)
    assert reader.read_sorted(crops, [40, 1, 30, 2], fake) == ["t0", "t1", "t2", "t3"]
    assert limits == [15, 72]


def _export(tmp_path, records):
    root = tmp_path / "data" / "manga109" / "train"
    (root / "images").mkdir(parents=True)
    for record in records:
        cv2.imwrite(str(root / record.image), np.full((300, 400), 255, np.uint8))
    (root / "labels.jsonl").write_text("".join(r.to_json() + "\n" for r in records),
                                       encoding="utf-8")
    return root


def test_read_then_clean_from_the_command_line(tmp_path, monkeypatch, capsys):
    records = [_page(["おはよう", "うん"]), _page([], [], "B__001_R"),
               _page(["待て"], None, "B__002_R")]
    _export(tmp_path, records)
    shapes = []

    def fake(crops, limit):
        shapes.append(crops.shape)
        return ["うんわかったよ"] * len(crops)

    monkeypatch.setattr(reader, "load_manga_ocr", lambda: fake)
    paths = ["--data", str(tmp_path / "data"), "--out", str(tmp_path / "out")]
    reads = tmp_path / "out" / "mangaocr-train.jsonl"
    reads.parent.mkdir()
    # A finished page and a line cut off by a crash: only the second is read again.
    reads.write_text(json.dumps({"page": "B__000_R", "reads": ["おはよう", "うんわかったよ"]})
                     + '\n{"page": "B__002', encoding="utf-8")
    assert main(["read", *paths]) == 0
    assert shapes == [(1, 224, 224)]
    decisions = tmp_path / "d.json"
    decisions.write_text(json.dumps({"B__002_R#0": {"verdict": "drop"}}))
    assert main(["clean", *paths, "--decisions", str(decisions)]) == 0
    rows = [json.loads(line) for line in
            (tmp_path / "out" / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["verdict"] for r in rows] == ["keep", "review", "drop"]
    assert json.loads((tmp_path / "out" / "train-summary.json").read_text())["unread"] == 0


def test_clean_without_reads_and_without_data(tmp_path, capsys):
    _export(tmp_path, [_page(["おはよう"])])
    assert main(["clean", "--data", str(tmp_path / "data"), "--out", str(tmp_path / "o")]) == 0
    assert json.loads(capsys.readouterr().out)["unread"] == 1
    assert main(["clean", "--data", str(tmp_path / "none"), "--out", str(tmp_path / "o")]) == 1
    assert "No exported labels" in capsys.readouterr().err
