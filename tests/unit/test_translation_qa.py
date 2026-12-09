"""Unit tests for the multi-agent translation orchestrator and QA parsing."""

from __future__ import annotations

import json

from image_translator.models.enums import SourceLang, TargetLang
from image_translator.models.translation import (
    GlossaryEntry,
    GlossaryHit,
    PageContext,
    QAResult,
    QAType,
)
from image_translator.providers.translation.fake import FakeTranslationProvider
from image_translator.translation.orchestrator import TranslationOrchestrator


def _ctx(**kw):
    base = dict(page_index=0, source_lang="ja", target_lang="en")
    base.update(kw)
    return PageContext(**base)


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


def test_all_pass_returns_translation_without_review():
    orch = TranslationOrchestrator(FakeTranslationProvider(target_tag="en"))
    out = orch.translate_region("こんにちは", region_id=0, source_lang=SourceLang.JA,
                                target_lang=TargetLang.EN, page_context=_ctx())
    assert out.text.startswith("[en]")
    assert out.needs_review is False
    assert len(out.qa_results) == 3  # context, grammar, naturalness


def test_qa_failure_triggers_one_retry_then_passes():
    calls = {"grammar": 0}

    def responder(system, user, json_mode):
        if json_mode:
            if "grammar" in user:
                calls["grammar"] += 1
                if calls["grammar"] == 1:
                    return json.dumps({"pass": False, "confidence": 0.3,
                                       "issues": [{"region_id": 0, "type": "grammar",
                                                   "detail": "x"}]})
            return json.dumps({"pass": True, "confidence": 0.9, "issues": []})
        return "[en] revised"

    orch = TranslationOrchestrator(FakeTranslationProvider(responder=responder))
    out = orch.translate_region("やあ", region_id=0, source_lang=SourceLang.JA,
                                target_lang=TargetLang.EN, page_context=_ctx())
    assert out.needs_review is False
    assert calls["grammar"] == 2  # original + one retry


def test_persistent_qa_failure_flags_for_review():
    def responder(system, user, json_mode):
        if json_mode:
            if "naturalness" in user:
                return json.dumps({"pass": False, "confidence": 0.2,
                                   "issues": [{"region_id": 0, "type": "naturalness",
                                               "detail": "stiff"}]})
            return json.dumps({"pass": True, "confidence": 0.9, "issues": []})
        return "[en] x"

    orch = TranslationOrchestrator(FakeTranslationProvider(responder=responder))
    out = orch.translate_region("あ", region_id=0, source_lang=SourceLang.JA,
                                target_lang=TargetLang.EN, page_context=_ctx())
    assert out.needs_review is True
    assert any("naturalness" in r for r in out.review_reasons)


def test_glossary_hits_injected_into_prompt():
    provider = FakeTranslationProvider(target_tag="en")
    orch = TranslationOrchestrator(provider)
    hit = GlossaryHit(entry=GlossaryEntry(source_text="田中", target_text="Tanaka"),
                      score=0.9)
    orch.translate_region("田中さん", region_id=0, source_lang=SourceLang.JA,
                          target_lang=TargetLang.EN, page_context=_ctx(glossary_hits=(hit,)))
    translate_calls = [c for c in provider.calls if not c[2]]
    assert any("Tanaka" in user for _, user, _ in translate_calls)


def test_empty_text_short_circuits():
    orch = TranslationOrchestrator(FakeTranslationProvider())
    out = orch.translate_region("  ", region_id=0, source_lang=SourceLang.JA,
                                target_lang=TargetLang.EN, page_context=_ctx())
    assert out.text == ""
    assert out.qa_results == []


def test_propose_glossary_parses_entries():
    def responder(system, user, json_mode):
        return json.dumps({"entries": [
            {"source_text": "田中", "target_text": "Tanaka",
             "entry_type": "character", "confidence": 0.9}]})

    orch = TranslationOrchestrator(FakeTranslationProvider(responder=responder))
    entries = orch.propose_glossary("田中さん", "Mr. Tanaka", source_lang=SourceLang.JA,
                                    target_lang=TargetLang.EN)
    assert len(entries) == 1
    assert entries[0].target_text == "Tanaka"
    assert entries[0].confidence == 0.9
