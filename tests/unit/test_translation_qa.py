"""Unit tests for the page-level translation orchestrator (roadmap step 6)."""

from __future__ import annotations

import json

import pytest

from image_translator.errors import TranslationError
from image_translator.models.enums import SourceLang, TargetLang
from image_translator.models.translation import (
    EntryType,
    GlossaryEntry,
    GlossaryHit,
    QAResult,
    QAType,
)
from image_translator.providers.translation.fake import FakeTranslationProvider
from image_translator.translation.orchestrator import (
    FALLBACK_CONFIDENCE,
    UNPARSEABLE_REVIEW_CONFIDENCE,
    TranslationOrchestrator,
)
from image_translator.translation.page import (
    PAGE_REVIEW_TASK,
    PAGE_TRANSLATE_TASK,
    PageItem,
)

ITEMS = [PageItem(0, "こんにちは"), PageItem(1, "行くよ"), PageItem(2, "田中さん")]


def _translate(orch, items=ITEMS, **kw):
    return orch.translate_page(items, source_lang=SourceLang.JA,
                               target_lang=TargetLang.EN, **kw)


def _bubbles(user: str) -> list[dict]:
    """The input bubbles of a page prompt (its last line is the JSON)."""
    return json.loads(user.strip().splitlines()[-1])["regions"]


def _echo_translation(user: str, prefix: str = "[en]", confidence: float = 0.9) -> str:
    return json.dumps({"regions": [
        {"id": b["id"], "translation": f"{prefix} {b['text']}",
         "confidence": confidence} for b in _bubbles(user)], "glossary": []})


def _verdict(issues=(), confidence=0.9) -> str:
    return json.dumps({"pass": not issues, "issues": list(issues),
                       "confidence": confidence})


def _kinds(provider) -> list[str]:
    """Each recorded call as 'translate', 'review' or 'plain'."""
    kinds = []
    for _, user, json_mode in provider.calls:
        if not json_mode:
            kinds.append("plain")
        elif user.startswith(PAGE_TRANSLATE_TASK):
            kinds.append("translate")
        elif user.startswith(PAGE_REVIEW_TASK):
            kinds.append("review")
        else:
            kinds.append("other")
    return kinds


# --- QA JSON model ----------------------------------------------------------
def test_qa_result_parses_failure_json():
    data = {"pass": False, "confidence": 0.4,
            "issues": [{"region_id": 2, "type": "grammar", "detail": "agreement"}]}
    result = QAResult.from_json(data)
    assert result.passed is False
    assert result.issues[0].type is QAType.GRAMMAR
    assert result.issues[0].region_id == 2


def test_qa_result_tolerates_garbage_fields():
    result = QAResult.from_json({"issues": [{"type": "nonsense"}]})
    # Bad issue dropped; defaults to a pass with empty issues.
    assert result.issues == ()


# --- one call per page --------------------------------------------------------
def test_whole_page_is_translated_in_one_call_without_review():
    provider = FakeTranslationProvider(target_tag="en")
    out = _translate(TranslationOrchestrator(provider), review=False)

    assert _kinds(provider) == ["translate"]
    assert _bubbles(provider.calls[0][1]) == [
        {"id": 0, "text": "こんにちは"}, {"id": 1, "text": "行くよ"},
        {"id": 2, "text": "田中さん"}]
    assert {rid: r.text for rid, r in out.regions.items()} == {
        0: "[en] こんにちは", 1: "[en] 行くよ", 2: "[en] 田中さん"}
    assert not any(r.needs_review for r in out.regions.values())


def test_char_limits_are_sent_as_max_chars():
    provider = FakeTranslationProvider(target_tag="en")
    _translate(TranslationOrchestrator(provider),
               items=[PageItem(4, "あ", char_limit=12)], review=False)
    assert _bubbles(provider.calls[0][1]) == [{"id": 4, "text": "あ", "max_chars": 12}]


def test_review_pass_runs_once_and_caps_confidence():
    def responder(system, user, json_mode):
        if user.startswith(PAGE_REVIEW_TASK):
            return _verdict(confidence=0.8)
        return _echo_translation(user, confidence=0.95)

    provider = FakeTranslationProvider(responder=responder)
    out = _translate(TranslationOrchestrator(provider), review=True)

    assert _kinds(provider) == ["translate", "review"]
    assert all(r.confidence == pytest.approx(0.8) for r in out.regions.values())
    assert not any(r.needs_review for r in out.regions.values())


def test_review_defaults_to_the_orchestrator_setting():
    provider = FakeTranslationProvider(target_tag="en")
    _translate(TranslationOrchestrator(provider, page_review=True))
    assert _kinds(provider) == ["translate", "review"]

    provider = FakeTranslationProvider(target_tag="en")
    _translate(TranslationOrchestrator(provider))  # page_review defaults to off
    assert _kinds(provider) == ["translate"]


def test_flagged_bubble_is_retried_alone_with_feedback_then_passes():
    reviews = []

    def responder(system, user, json_mode):
        if user.startswith(PAGE_REVIEW_TASK):
            reviews.append(_bubbles(user))
            if len(reviews) == 1:
                return _verdict([{"region_id": 1, "type": "context",
                                  "detail": "wrong subject", "suggested_fix": "We're going"}])
            return _verdict(confidence=0.85)
        retry = "A reviewer found problems" in user
        return _echo_translation(user, prefix="[fixed]" if retry else "[en]")

    provider = FakeTranslationProvider(responder=responder)
    out = _translate(TranslationOrchestrator(provider), review=True)

    assert _kinds(provider) == ["translate", "review", "translate", "review"]
    retry_user = provider.calls[2][1]
    assert [b["id"] for b in _bubbles(retry_user)] == [1]
    assert "wrong subject" in retry_user and "We're going" in retry_user
    assert '"[en] 行くよ"' in retry_user  # previous translation is quoted
    assert "こんにちは" in retry_user  # unflagged bubbles shown as context
    assert [b["id"] for b in reviews[1]] == [1]  # only the retried bubble re-reviewed
    assert out.regions[1].text == "[fixed] 行くよ"
    assert out.regions[1].needs_review is False
    assert out.regions[1].confidence == pytest.approx(0.85)
    assert out.regions[0].text == "[en] こんにちは"


def test_persistent_review_failure_flags_only_that_bubble():
    def responder(system, user, json_mode):
        if user.startswith(PAGE_REVIEW_TASK):
            return _verdict([{"region_id": 2, "type": "naturalness", "detail": "stiff"}],
                            confidence=0.3)
        return _echo_translation(user)

    provider = FakeTranslationProvider(responder=responder)
    out = _translate(TranslationOrchestrator(provider), review=True)

    assert _kinds(provider) == ["translate", "review", "translate", "review"]  # one retry
    assert out.regions[2].needs_review is True
    assert out.regions[2].review_reasons == ("naturalness: stiff",)
    assert out.regions[0].needs_review is False
    assert out.regions[1].needs_review is False


def test_review_issues_for_unknown_regions_are_ignored():
    def responder(system, user, json_mode):
        if user.startswith(PAGE_REVIEW_TASK):
            return _verdict([{"region_id": 99, "type": "grammar", "detail": "x"},
                             {"type": "grammar", "detail": "no id"}])
        return _echo_translation(user)

    provider = FakeTranslationProvider(responder=responder)
    out = _translate(TranslationOrchestrator(provider), review=True)
    assert _kinds(provider) == ["translate", "review"]
    assert not any(r.needs_review for r in out.regions.values())


def test_unparseable_review_is_a_low_confidence_pass():
    def responder(system, user, json_mode):
        if user.startswith(PAGE_REVIEW_TASK):
            return "Looks good to me!"
        return _echo_translation(user, confidence=0.95)

    out = _translate(TranslationOrchestrator(FakeTranslationProvider(responder=responder)),
                     review=True)
    assert all(r.confidence == UNPARSEABLE_REVIEW_CONFIDENCE for r in out.regions.values())
    assert not any(r.needs_review for r in out.regions.values())


def test_low_self_confidence_is_flagged_when_review_is_off():
    def responder(system, user, json_mode):
        return json.dumps({"regions": [
            {"id": 0, "translation": "Hi", "confidence": 0.9},
            {"id": 1, "translation": "Going", "confidence": 0.3,
             "note": "subject unclear"},
            {"id": 2, "translation": "Tanaka", "confidence": 0.9}]})

    out = _translate(TranslationOrchestrator(FakeTranslationProvider(responder=responder)),
                     review=False)
    assert out.regions[1].needs_review is True
    assert out.regions[1].review_reasons == ("low_confidence: subject unclear",)
    assert out.regions[0].needs_review is False


def test_low_self_confidence_is_flagged_even_if_the_review_passes_it():
    # Regression: a placeholder for unreadable text was typeset without a flag.
    def responder(system, user, json_mode):
        if user.startswith(PAGE_REVIEW_TASK):
            return _verdict(confidence=0.9)
        return json.dumps({"regions": [
            {"id": 0, "translation": "Hi", "confidence": 0.5},
            {"id": 1, "translation": "[unreadable]", "confidence": 0.05,
             "note": "garbled OCR"},
            {"id": 2, "translation": "Tanaka", "confidence": 0.9}]})

    provider = FakeTranslationProvider(responder=responder)
    out = _translate(TranslationOrchestrator(provider), review=True)
    assert _kinds(provider) == ["translate", "review"]   # a flag, not a retry
    assert out.regions[1].needs_review is True
    assert out.regions[1].review_reasons == ("low_confidence: garbled OCR",)
    assert not out.regions[0].needs_review and not out.regions[2].needs_review


# --- broken JSON: smaller batches, then plain-text fallback --------------------
def test_missing_ids_are_retried_as_a_smaller_batch():
    def responder(system, user, json_mode):
        bubbles = _bubbles(user)
        kept = [b for b in bubbles if b["id"] != 1] if len(bubbles) > 1 else bubbles
        return json.dumps({"regions": [
            {"id": b["id"], "translation": f"[en] {b['text']}"} for b in kept]})

    provider = FakeTranslationProvider(responder=responder)
    out = _translate(TranslationOrchestrator(provider), review=False)

    assert _kinds(provider) == ["translate", "translate"]
    assert [b["id"] for b in _bubbles(provider.calls[1][1])] == [1]
    assert out.regions[1].text == "[en] 行くよ"


def test_unusable_json_splits_the_batch_in_half():
    items = [PageItem(i, f"台詞{i}") for i in range(4)]

    def responder(system, user, json_mode):
        bubbles = _bubbles(user)
        if len(bubbles) > 1:
            return "Sure! Here are the translations: ..."
        return _echo_translation(user)

    provider = FakeTranslationProvider(responder=responder)
    out = _translate(TranslationOrchestrator(provider), items=items, review=False)

    sizes = [len(_bubbles(user)) for _, user, _ in provider.calls]
    assert sizes == [4, 2, 1, 1, 2, 1, 1]
    assert [out.regions[i].text for i in range(4)] == [f"[en] 台詞{i}" for i in range(4)]
    assert "plain" not in _kinds(provider)


def test_single_bubble_falls_back_to_plain_text_when_json_never_works():
    def responder(system, user, json_mode):
        if json_mode:
            return "not json"
        return "Plain line"

    provider = FakeTranslationProvider(responder=responder)
    out = _translate(TranslationOrchestrator(provider), review=False)

    assert _kinds(provider).count("plain") == 3
    assert all(r.text == "Plain line" for r in out.regions.values())
    assert all(r.confidence == FALLBACK_CONFIDENCE for r in out.regions.values())
    assert not any(r.needs_review for r in out.regions.values())
    plain_user = next(user for _, user, json_mode in provider.calls if not json_mode)
    assert "Other bubbles on this page" in plain_user  # context kept in the fallback


def test_empty_fallback_translation_is_flagged():
    def responder(system, user, json_mode):
        return "not json" if json_mode else "   "

    out = _translate(TranslationOrchestrator(FakeTranslationProvider(responder=responder)),
                     items=[PageItem(0, "あ")], review=False)
    assert out.regions[0].needs_review is True
    assert out.regions[0].review_reasons == ("empty_translation",)


# --- glossary -------------------------------------------------------------------
def test_glossary_hits_are_in_the_prompt_and_terms_used_tracked():
    provider = FakeTranslationProvider(
        responder=lambda s, u, j: json.dumps({"regions": [
            {"id": 0, "translation": "Hello"},
            {"id": 1, "translation": "Let's go"},
            {"id": 2, "translation": "Mr. Tanaka"}]}))
    hit = GlossaryHit(entry=GlossaryEntry(source_text="田中", target_text="Tanaka"),
                      score=0.9)
    out = _translate(TranslationOrchestrator(provider), glossary_hits=(hit,),
                     review=False)

    assert "田中 -> Tanaka" in provider.calls[0][1]
    assert out.regions[2].glossary_terms_used == ("Tanaka",)
    assert out.regions[0].glossary_terms_used == ()


def test_glossary_candidates_are_returned_with_first_seen():
    def responder(system, user, json_mode):
        return json.dumps({
            "regions": [{"id": b["id"], "translation": "x"} for b in _bubbles(user)],
            "glossary": [
                {"source_text": "田中", "target_text": "Tanaka",
                 "entry_type": "character", "confidence": 0.9},
                {"source_text": "田中", "target_text": "Tanaka",
                 "entry_type": "character", "confidence": 0.9},  # duplicate
                {"source_text": "", "target_text": "nothing"}]})

    out = _translate(TranslationOrchestrator(FakeTranslationProvider(responder=responder)),
                     review=False, first_seen="job:j page:3")
    assert len(out.glossary) == 1
    entry = out.glossary[0]
    assert (entry.source_text, entry.target_text) == ("田中", "Tanaka")
    assert entry.entry_type is EntryType.CHARACTER
    assert entry.confidence == 0.9
    assert entry.first_seen == "job:j page:3"


# --- edge cases -----------------------------------------------------------------
def test_blank_bubbles_skip_the_model():
    provider = FakeTranslationProvider()
    out = _translate(TranslationOrchestrator(provider),
                     items=[PageItem(0, "  "), PageItem(1, "")], review=True)
    assert provider.calls == []
    assert out.regions[0].text == "" and out.regions[1].text == ""
    assert not out.regions[0].needs_review


def test_blank_bubble_is_not_sent_but_still_returned():
    provider = FakeTranslationProvider(target_tag="en")
    out = _translate(TranslationOrchestrator(provider),
                     items=[PageItem(0, " "), PageItem(1, "やあ")], review=False)
    assert [b["id"] for b in _bubbles(provider.calls[0][1])] == [1]
    assert out.regions[0].text == ""
    assert out.regions[1].text == "[en] やあ"


def test_provider_error_propagates():
    def responder(system, user, json_mode):
        raise TranslationError("server down")

    with pytest.raises(TranslationError):
        _translate(TranslationOrchestrator(FakeTranslationProvider(responder=responder)))


def test_sfx_still_takes_one_plain_pass():
    provider = FakeTranslationProvider(target_tag="en")
    out = TranslationOrchestrator(provider).translate_sfx("ドン", target_lang=TargetLang.EN)
    assert _kinds(provider) == ["plain"]
    assert out.text == "[en] ドン"


# --- regressions from step 6 QA ----------------------------------------------
@pytest.mark.parametrize("reply", [
    '{"pass": false, "issues": "none"}',
    '{"pass": false, "issues": 5}',
    '{"pass": false, "issues": {"a": 1}}',
    '{"pass": false, "issues": ["x", null]}',
])
def test_odd_review_json_does_not_crash_the_page(reply):
    def responder(system, user, json_mode):
        if user.startswith(PAGE_REVIEW_TASK):
            return reply
        return _echo_translation(user)

    out = _translate(TranslationOrchestrator(FakeTranslationProvider(responder=responder)),
                     review=True)
    assert [out.regions[i].text for i in range(3)] == [
        "[en] こんにちは", "[en] 行くよ", "[en] 田中さん"]


def test_review_call_error_keeps_the_drafts():
    def responder(system, user, json_mode):
        if user.startswith(PAGE_REVIEW_TASK):
            raise TranslationError("429 rate limited")
        return _echo_translation(user, confidence=0.9)

    out = _translate(TranslationOrchestrator(FakeTranslationProvider(responder=responder)),
                     review=True)
    assert out.regions[1].text == "[en] 行くよ"
    assert all(r.confidence == UNPARSEABLE_REVIEW_CONFIDENCE for r in out.regions.values())
    assert not any(r.needs_review for r in out.regions.values())


def test_retry_call_error_keeps_drafts_and_the_flag():
    def responder(system, user, json_mode):
        if user.startswith(PAGE_REVIEW_TASK):
            return _verdict([{"region_id": 1, "type": "grammar", "detail": "tense"}])
        if "A reviewer found problems" in user:
            raise TranslationError("timeout")
        return _echo_translation(user)

    out = _translate(TranslationOrchestrator(FakeTranslationProvider(responder=responder)),
                     review=True)
    assert out.regions[1].text == "[en] 行くよ"
    assert out.regions[1].needs_review is True
    assert out.regions[1].review_reasons == ("grammar: tense",)
    assert out.regions[0].needs_review is False


def test_out_of_range_review_confidence_is_clamped():
    def responder(system, user, json_mode):
        if user.startswith(PAGE_REVIEW_TASK):
            return _verdict(confidence=-3)
        return _echo_translation(user)

    out = _translate(TranslationOrchestrator(FakeTranslationProvider(responder=responder)),
                     review=True)
    assert all(r.confidence == 0.0 for r in out.regions.values())
