"""Unit tests for page-level prompt building and JSON parsing."""

from __future__ import annotations

import json

from image_translator.models.enums import SourceLang, TargetLang
from image_translator.models.translation import GlossaryEntry, GlossaryHit, QAType
from image_translator.translation.page import (
    DEFAULT_LINE_CONFIDENCE,
    PAGE_REVIEW_TASK,
    PAGE_TRANSLATE_TASK,
    DraftLine,
    PageItem,
    build_page_review_prompt,
    build_page_translate_prompt,
    format_issues,
    group_issues,
    parse_glossary_entries,
    parse_json_object,
    parse_page_review,
    parse_page_translation,
)


def _last_json(prompt: str) -> dict:
    return json.loads(prompt.strip().splitlines()[-1])


def test_translate_prompt_lists_bubbles_in_order_as_json():
    prompt = build_page_translate_prompt(
        [PageItem(3, "やあ", char_limit=10), PageItem(1, "田中")],
        source_lang=SourceLang.JA, target_lang=TargetLang.ZH)
    assert prompt.startswith(PAGE_TRANSLATE_TASK)
    assert "Target language: zh" in prompt
    assert _last_json(prompt) == {"regions": [
        {"id": 3, "text": "やあ", "max_chars": 10}, {"id": 1, "text": "田中"}]}
    assert "Glossary" not in prompt and "reviewer" not in prompt


def test_translate_prompt_includes_glossary_context_and_feedback():
    hit = GlossaryHit(GlossaryEntry(source_text="田中", target_text="Tanaka"), 0.9)
    prompt = build_page_translate_prompt(
        [PageItem(0, "やあ")], source_lang=SourceLang.JA, target_lang=TargetLang.EN,
        glossary_hits=[hit], context_texts=["前の台詞"],
        feedback={0: "[grammar] tense."})
    assert "- 田中 -> Tanaka" in prompt
    assert "- 前の台詞" in prompt
    assert "- id 0: [grammar] tense." in prompt


def test_parse_translation_keeps_valid_lines_only():
    raw = "```json\n" + json.dumps({"regions": [
        {"id": 0, "translation": " Hi ", "confidence": 0.8, "note": "ok"},
        {"id": "1", "translation": "Bye"},            # string id, no confidence
        {"id": 2, "translation": "   "},               # blank -> dropped
        {"id": 9, "translation": "stray"},             # unknown id -> dropped
        {"id": 0, "translation": "duplicate"},         # duplicate -> first wins
        {"translation": "no id"},
        "garbage",
    ], "glossary": [{"source_text": "a", "target_text": "b"}, "bad"]}) + "\n```"
    drafts, glossary = parse_page_translation(raw, [0, 1, 2])
    assert drafts == {0: DraftLine("Hi", 0.8, "ok"),
                      1: DraftLine("Bye", DEFAULT_LINE_CONFIDENCE, "")}
    assert glossary == [{"source_text": "a", "target_text": "b"}]


def test_parse_translation_clamps_bad_confidences():
    raw = json.dumps({"regions": [
        {"id": 0, "translation": "a", "confidence": 3},
        {"id": 1, "translation": "b", "confidence": -1},
        {"id": 2, "translation": "c", "confidence": "high"},
        {"id": 3, "translation": "d", "confidence": float("nan")}]})
    drafts, _ = parse_page_translation(raw, range(4))
    assert [drafts[i].confidence for i in range(4)] == [
        1.0, 0.0, DEFAULT_LINE_CONFIDENCE, DEFAULT_LINE_CONFIDENCE]


def test_parse_translation_rejects_replies_without_a_regions_list():
    assert parse_page_translation("I can't do that.", [0]) is None
    assert parse_page_translation('{"translations": []}', [0]) is None
    assert parse_page_translation('{"regions": "nope"}', [0]) is None
    assert parse_page_translation('{"regions": [', [0]) is None


def test_parse_glossary_entries_skips_bad_items():
    entries = parse_glossary_entries([
        {"source_text": "田中", "target_text": "Tanaka", "entry_type": "character",
         "confidence": 0.9},
        {"source_text": "東京", "target_text": "Tokyo", "entry_type": "setting"},
        {"source_text": "x", "target_text": "y", "entry_type": "weird"},
        {"source_text": "x"},
    ], first_seen="job:a page:1")
    assert [(e.source_text, e.target_text) for e in entries] == [
        ("田中", "Tanaka"), ("東京", "Tokyo")]
    assert entries[1].confidence == 0.0  # missing confidence never auto-writes
    assert all(e.first_seen == "job:a page:1" for e in entries)


def test_review_prompt_pairs_source_and_translation():
    items = [PageItem(0, "やあ"), PageItem(1, "田中")]
    prompt = build_page_review_prompt(
        items, {0: DraftLine("Hey", 0.9), 1: DraftLine("Tanaka", 0.9)},
        target_lang=TargetLang.EN)
    assert prompt.startswith(PAGE_REVIEW_TASK)
    assert "all three" in prompt
    assert _last_json(prompt) == {"regions": [
        {"id": 0, "source": "やあ", "translation": "Hey"},
        {"id": 1, "source": "田中", "translation": "Tanaka"}]}


def test_parse_review_and_group_issues():
    verdict = parse_page_review(json.dumps({"pass": False, "confidence": 0.5, "issues": [
        {"region_id": 1, "type": "grammar", "detail": "tense", "suggested_fix": "went"},
        {"region_id": 1, "type": "naturalness", "detail": "stiff"},
        {"region_id": 7, "type": "context", "detail": "not on page"},
        {"type": "context", "detail": "no region"}]}))
    assert verdict is not None and verdict.confidence == 0.5
    grouped = group_issues(verdict, [0, 1])
    assert list(grouped) == [1]
    assert [i.type for i in grouped[1]] == [QAType.GRAMMAR, QAType.NATURALNESS]
    assert format_issues(grouped[1]) == ("[grammar] tense. Suggested: went "
                                         "[naturalness] stiff.")
    assert parse_page_review("no json here") is None


def test_parse_json_object_handles_prose_and_non_objects():
    assert parse_json_object('Here: {"a": 1} done') == {"a": 1}
    assert parse_json_object("[1, 2]") is None
    assert parse_json_object("{broken") is None


def test_parse_translation_ignores_non_string_text_and_non_integer_ids():
    raw = json.dumps({"regions": [
        {"id": 0, "translation": {"a": 1}},   # not a string -> missing
        {"id": 1.9, "translation": "float id"},
        {"id": True, "translation": "bool id"},
        {"id": " 2 ", "translation": "ok", "note": ["x"]}]})
    drafts, _ = parse_page_translation(raw, [0, 1, 2])
    assert drafts == {2: DraftLine("ok", DEFAULT_LINE_CONFIDENCE, "")}


def test_parse_translation_skips_malformed_string_ids():
    raw = json.dumps({"regions": [
        {"id": "--5", "translation": "a"},
        {"id": "²", "translation": "b"},
        {"id": "abc", "translation": "c"},
        {"id": "3", "translation": "ok"}]}, ensure_ascii=False)
    drafts, _ = parse_page_translation(raw, [3])
    assert list(drafts) == [3]


def test_glossary_entries_ignore_non_string_fields():
    assert parse_glossary_entries([{"source_text": ["田中"], "target_text": "Tanaka"}]) == []
