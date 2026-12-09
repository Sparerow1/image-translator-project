"""Multi-agent translation orchestrator (``PLAN.md`` Rounds 16–17).

For each dialogue region: primary translate pass, then sequential QA subagents
(context -> grammar -> naturalness) using the *same* provider with different
skill prompts, one auto-retry on any QA failure, then flag for review if still
failing. SFX regions take a single lightweight naturalness pass.

The orchestrator is thread-agnostic and provider-agnostic — Sakura, Qwen,
Claude, and OpenAI all run this same chain.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..errors import TranslationError
from ..models.enums import SourceLang, TargetLang
from ..models.translation import PageContext, QAResult, QAType
from ..providers.translation.base import TranslationProvider
from .skills import SkillLibrary, default_skill_library

if TYPE_CHECKING:
    from ..models.translation import GlossaryEntry

logger = logging.getLogger(__name__)

MAX_TRANSLATE_RETRIES = 1


@dataclass(slots=True)
class OrchestratedTranslation:
    """Outcome of the orchestrator for one region."""

    text: str
    confidence: float
    needs_review: bool = False
    review_reasons: tuple[str, ...] = ()
    qa_results: list[QAResult] = field(default_factory=list)
    glossary_terms_used: tuple[str, ...] = ()


class TranslationOrchestrator:
    """Drives translate + 3-pass QA + retry over a single provider."""

    def __init__(self, provider: TranslationProvider, *,
                 skills: SkillLibrary | None = None,
                 temperature: float = 0.1) -> None:
        self.provider = provider
        self.skills = skills or default_skill_library()
        self.temperature = temperature

    # --- public API -------------------------------------------------------
    def translate_region(self, ocr_text: str, *, region_id: int,
                         source_lang: SourceLang, target_lang: TargetLang,
                         page_context: PageContext) -> OrchestratedTranslation:
        """Translate one dialogue region through the full QA chain."""
        if not ocr_text.strip():
            return OrchestratedTranslation(text="", confidence=1.0)

        glossary_terms = tuple(h.entry.target_text for h in page_context.glossary_hits)
        feedback: str | None = None
        last: OrchestratedTranslation | None = None

        for attempt in range(MAX_TRANSLATE_RETRIES + 1):
            draft = self._translate_pass(ocr_text, source_lang, target_lang,
                                         page_context, feedback)
            qa_results = self._run_qa_chain(ocr_text, draft, region_id, target_lang,
                                            page_context)
            failures = [qa for qa in qa_results if not qa.passed]
            confidence = _aggregate_confidence(qa_results)
            last = OrchestratedTranslation(
                text=draft, confidence=confidence, qa_results=qa_results,
                glossary_terms_used=glossary_terms,
            )
            if not failures:
                return last
            feedback = _format_feedback(failures)
            logger.debug("QA failed for region %s (attempt %s): %s",
                         region_id, attempt, feedback)

        assert last is not None
        reasons = tuple(f"{qa.issues[0].type.value}: {qa.issues[0].detail}"
                        for qa in last.qa_results
                        if not qa.passed and qa.issues)
        last.needs_review = True
        last.review_reasons = reasons or ("qa_failed",)
        return last

    def propose_glossary(self, ocr_text: str, translation: str, *,
                         source_lang: SourceLang, target_lang: TargetLang,
                         first_seen: str = "") -> list[GlossaryEntry]:
        """Ask the provider to extract glossary candidates (names/terms).

        Returns proposed entries with confidence; the caller applies the
        confidence/conflict gate via :class:`SeriesWorkspace`. Tolerant of
        empty/non-JSON output (returns ``[]``) so a weak model never blocks.
        """
        from ..models.translation import EntryType, GlossaryEntry

        if not ocr_text.strip() or not translation.strip():
            return []
        system = (
            "You extract glossary entries from a translated comic line. "
            "Identify proper nouns: character names, nicknames, place/setting "
            "names, and recurring jargon. Respond with one JSON object: "
            '{"entries": [{"source_text": "...", "target_text": "...", '
            '"entry_type": "character|nickname|setting|jargon", '
            '"confidence": 0.0}]}. Return an empty list if none.'
        )
        user = (f"Source ({source_lang.value}): {ocr_text}\n"
                f"Translation ({target_lang.value}): {translation}")
        try:
            raw = self.provider.complete(system, user, temperature=0.0,
                                         json_mode=True)
        except TranslationError:
            return []
        data = _parse_json(raw)
        if not data:
            return []
        entries: list[GlossaryEntry] = []
        for item in data.get("entries", []) or []:
            try:
                entries.append(GlossaryEntry(
                    source_text=str(item["source_text"]),
                    target_text=str(item["target_text"]),
                    entry_type=EntryType(str(item.get("entry_type", "character"))),
                    confidence=float(item.get("confidence", 0.0)),
                    first_seen=first_seen,
                ))
            except (KeyError, ValueError, TypeError):
                continue
        return entries

    def translate_sfx(self, ocr_text: str, *, target_lang: TargetLang
                      ) -> OrchestratedTranslation:
        """Single lightweight pass for SFX (naturalness only, no QA chain)."""
        if not ocr_text.strip():
            return OrchestratedTranslation(text="", confidence=1.0)
        system = self.skills.sfx_system_prompt(target_lang)
        user = (f"Translate this sound effect into {target_lang.value}. "
                f"Return only the translated SFX, no notes.\n\n{ocr_text}")
        try:
            text = self.provider.complete(system, user, temperature=self.temperature)
        except TranslationError:
            raise
        return OrchestratedTranslation(text=text.strip(), confidence=0.8)

    # --- passes -----------------------------------------------------------
    def _translate_pass(self, ocr_text: str, source_lang: SourceLang,
                        target_lang: TargetLang, ctx: PageContext,
                        feedback: str | None) -> str:
        system = self.skills.translate_system_prompt(source_lang, target_lang)
        user = _build_translate_prompt(ocr_text, source_lang, target_lang, ctx,
                                       feedback)
        text = self.provider.complete(system, user, temperature=self.temperature)
        return text.strip()

    def _run_qa_chain(self, ocr_text: str, draft: str, region_id: int,
                      target_lang: TargetLang, ctx: PageContext) -> list[QAResult]:
        passes = (
            (QAType.CONTEXT, self.skills.context_clues()),
            (QAType.GRAMMAR, self.skills.target_grammar(target_lang)),
            (QAType.NATURALNESS, self.skills.naturalness(target_lang)),
        )
        results: list[QAResult] = []
        for qa_type, aspect_skill in passes:
            results.append(self._qa_pass(qa_type, aspect_skill, ocr_text, draft,
                                         region_id, target_lang, ctx))
        return results

    def _qa_pass(self, qa_type: QAType, aspect_skill: str, ocr_text: str,
                 draft: str, region_id: int, target_lang: TargetLang,
                 ctx: PageContext) -> QAResult:
        system = f"{self.skills.qa_checklist()}\n\n{aspect_skill}"
        user = _build_qa_prompt(qa_type, ocr_text, draft, region_id, target_lang, ctx)
        raw = self.provider.complete(system, user, temperature=0.0, json_mode=True)
        data = _parse_json(raw)
        if data is None:
            # Weak local LLM produced non-JSON: degrade to a soft pass with low
            # confidence rather than blocking (PLAN.md risk register).
            logger.debug("QA pass %s returned non-JSON; treating as low-confidence",
                         qa_type.value)
            return QAResult(passed=True, confidence=0.4)
        return QAResult.from_json(data, default_region_id=region_id)


def _build_translate_prompt(ocr_text: str, source_lang: SourceLang,
                            target_lang: TargetLang, ctx: PageContext,
                            feedback: str | None) -> str:
    lines = [
        f"Source language: {source_lang.value}",
        f"Target language: {target_lang.value}",
    ]
    if ctx.sibling_texts:
        siblings = "\n".join(f"- {s}" for s in ctx.sibling_texts)
        lines.append(f"Other bubbles on this page (reading order):\n{siblings}")
    if ctx.glossary_hits:
        gloss = "\n".join(f"- {h.entry.source_text} -> {h.entry.target_text}"
                          for h in ctx.glossary_hits)
        lines.append(f"Glossary (use these canonical translations):\n{gloss}")
    if ctx.char_limit:
        lines.append(f"Soft length hint: keep under ~{ctx.char_limit} characters.")
    if feedback:
        lines.append(f"Revise to fix these QA issues:\n{feedback}")
    lines.append(f"Text to translate:\n{ocr_text}")
    lines.append("Return only the translated line, with no quotes or notes.")
    return "\n\n".join(lines)


def _build_qa_prompt(qa_type: QAType, ocr_text: str, draft: str, region_id: int,
                     target_lang: TargetLang, ctx: PageContext) -> str:
    lines = [
        f"Region id: {region_id}",
        f"Target language: {target_lang.value}",
        f"Source text: {ocr_text}",
        f"Translation: {draft}",
        f"Check ONLY the '{qa_type.value}' aspect. Return the JSON verdict.",
    ]
    if ctx.glossary_hits:
        gloss = "\n".join(f"- {h.entry.source_text} -> {h.entry.target_text}"
                          for h in ctx.glossary_hits)
        lines.insert(3, f"Glossary:\n{gloss}")
    return "\n".join(lines)


def _aggregate_confidence(qa_results: list[QAResult]) -> float:
    if not qa_results:
        return 1.0
    return min(qa.confidence for qa in qa_results)


def _format_feedback(failures: list[QAResult]) -> str:
    parts: list[str] = []
    for qa in failures:
        for issue in qa.issues:
            fix = f" Suggested: {issue.suggested_fix}" if issue.suggested_fix else ""
            parts.append(f"[{issue.type.value}] {issue.detail}.{fix}")
    return "\n".join(parts) if parts else "QA reported a failure."


def _parse_json(raw: str) -> dict | None:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw[raw.find("{"):]
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    try:
        return json.loads(raw[start:end + 1])
    except json.JSONDecodeError:
        return None
