"""Data models for the translation orchestrator, RAG glossary, and QA passes.

Mirrors the schemas in ``PLAN.md`` ("Glossary entry schema", "QA subagent
output (JSON schema)", "Confidence thresholds").
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum


class EntryType(str, Enum):
    """Kind of glossary entry (``PLAN.md`` glossary schema ``entry_type``)."""

    CHARACTER = "character"
    NICKNAME = "nickname"
    SETTING = "setting"
    JARGON = "jargon"


@dataclass(frozen=True, slots=True)
class GlossaryEntry:
    """A per-series, per-target-language canonical translation.

    Stored in the series :class:`~image_translator.rag.workspace.SeriesWorkspace`
    ChromaDB collection. ``canonical_id`` links a name and its nicknames to one
    entity across pages.
    """

    source_text: str
    target_text: str
    entry_type: EntryType = EntryType.CHARACTER
    canonical_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    aliases: tuple[str, ...] = ()
    confidence: float = 1.0
    first_seen: str = ""  # "job:<id> page:<n>" metadata


@dataclass(frozen=True, slots=True)
class GlossaryHit:
    """A glossary entry matched against OCR text at translate time."""

    entry: GlossaryEntry
    score: float  # similarity score in [0, 1]


@dataclass(frozen=True, slots=True)
class PageContext:
    """Context available to the translator for one page.

    Per ``PLAN.md`` context scope (v1): current-page OCR strings plus RAG hits
    — no raw cross-page dialogue unless promoted to the glossary.
    """

    page_index: int
    source_lang: str
    target_lang: str
    sibling_texts: tuple[str, ...] = ()  # other bubbles' OCR on this page
    glossary_hits: tuple[GlossaryHit, ...] = ()
    char_limit: int | None = None  # soft per-bubble typeset hint


class QAType(str, Enum):
    """QA issue category (``PLAN.md`` issue ``type`` values)."""

    CONTEXT = "context"
    GRAMMAR = "grammar"
    NATURALNESS = "naturalness"


@dataclass(frozen=True, slots=True)
class QAIssue:
    """One issue reported by a QA subagent pass."""

    region_id: int
    type: QAType
    detail: str
    suggested_fix: str = ""


@dataclass(frozen=True, slots=True)
class QAResult:
    """Structured output of a single QA pass (``PLAN.md`` JSON schema)."""

    passed: bool
    confidence: float
    issues: tuple[QAIssue, ...] = ()

    @classmethod
    def from_json(cls, data: dict, *, default_region_id: int = 0) -> QAResult:
        """Parse a provider's JSON response into a :class:`QAResult`.

        Tolerant of missing fields so a weak local LLM's noisy output degrades
        to "needs review" rather than crashing (``PLAN.md`` risk register).
        """
        issues: list[QAIssue] = []
        raw_issues = data.get("issues")
        for raw in raw_issues if isinstance(raw_issues, list) else []:
            if not isinstance(raw, dict):
                continue
            try:
                issues.append(
                    QAIssue(
                        region_id=int(raw.get("region_id", default_region_id)),
                        type=QAType(str(raw.get("type", "context"))),
                        detail=str(raw.get("detail", "")),
                        suggested_fix=str(raw.get("suggested_fix", "")),
                    )
                )
            except (ValueError, TypeError):
                continue
        passed = bool(data.get("pass", not issues))
        try:
            confidence = float(data.get("confidence", 1.0 if passed else 0.0))
        except (ValueError, TypeError):
            confidence = 0.0
        if confidence != confidence:  # NaN
            confidence = 0.0
        confidence = min(max(confidence, 0.0), 1.0)
        return cls(passed=passed, confidence=confidence, issues=tuple(issues))
