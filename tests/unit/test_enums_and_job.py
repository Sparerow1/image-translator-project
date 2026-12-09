"""Unit tests for the fixed source language and job validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from image_translator.models import enums
from image_translator.models.enums import SOURCE_LANG, SourceLang, TargetLang
from image_translator.models.job import TranslationJob


def test_source_language_is_japanese_only():
    assert SOURCE_LANG is SourceLang.JA
    assert [lang.value for lang in SourceLang] == ["ja"]


def test_content_type_switch_is_gone():
    # Manhwa/Korean support was removed; there is no content type to pick.
    assert not hasattr(enums, "ContentType")


def test_job_source_lang_is_always_japanese():
    job = TranslationJob(job_id="j", target_lang=TargetLang.ZH,
                         image_paths=[Path("a.png")], series_slug="s")
    assert job.source_lang is SourceLang.JA


@pytest.mark.parametrize("count", [0, 11])
def test_job_rejects_out_of_range_image_counts(count):
    paths = [Path(f"{i}.png") for i in range(count)]
    with pytest.raises(ValueError):
        TranslationJob(job_id="j", target_lang=TargetLang.EN, image_paths=paths,
                       series_slug="s")
