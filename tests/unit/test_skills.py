"""Unit tests for the bundled skill library."""

from __future__ import annotations

from image_translator.models.enums import SourceLang, TargetLang
from image_translator.translation.skills import SkillLibrary


def test_all_bundled_skill_files_load():
    skills = SkillLibrary()
    assert skills.source_grammar(SourceLang.JA)
    assert skills.target_grammar(TargetLang.ZH)
    assert skills.target_grammar(TargetLang.EN)
    assert skills.naturalness(TargetLang.ZH)
    assert skills.naturalness(TargetLang.EN)
    assert skills.context_clues()
    assert skills.qa_checklist()


def test_translate_prompt_composes_relevant_skills():
    skills = SkillLibrary()
    prompt = skills.translate_system_prompt(SourceLang.JA, TargetLang.EN)
    assert "Japanese" in prompt
    assert "English" in prompt
    assert "faithful" in prompt.lower()


def test_skill_files_are_cached(monkeypatch):
    skills = SkillLibrary()
    first = skills.qa_checklist()
    # Second load returns the cached string without re-reading.
    assert skills.qa_checklist() is first
