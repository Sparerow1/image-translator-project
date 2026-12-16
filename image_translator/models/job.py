"""Job-level data models: a translation job and its result."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .enums import SOURCE_LANG, SourceLang, TargetLang


@dataclass(slots=True)
class TranslationJob:
    """A unit of user work: 1–10 Japanese manga pages to translate.

    The source language is always Japanese (:data:`SOURCE_LANG`); only the
    target language is chosen per job.
    """

    job_id: str
    target_lang: TargetLang
    image_paths: list[Path]
    series_slug: str
    translate_sfx: bool = False
    output_dir: Path | None = None
    review_enabled: bool = False

    @property
    def source_lang(self) -> SourceLang:
        """Source language of the pages (always Japanese)."""
        return SOURCE_LANG

    def __post_init__(self) -> None:
        if not 1 <= len(self.image_paths) <= 10:
            raise ValueError(
                f"A job imports 1–10 images, got {len(self.image_paths)}"
            )


@dataclass(slots=True)
class JobResult:
    """Outcome of a completed job."""

    job_id: str
    output_paths: list[Path] = field(default_factory=list)
    total_regions: int = 0
    flagged_regions: int = 0
    pending_glossary: int = 0
    # Problems the user should see after the run (e.g. no font for the
    # target language).
    notices: list[str] = field(default_factory=list)
