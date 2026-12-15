"""Page-level translation orchestrator (roadmap step 6).

For each page: **one JSON call** translates every dialogue bubble together, in
reading order, and proposes glossary entries. An optional **page review** call
then checks all bubbles at once (context, grammar, naturalness); flagged
bubbles are retried once with the reviewer's feedback and reviewed again, and
any still failing are flagged for the Review UI. SFX regions take a single
lightweight naturalness pass.

When a model's JSON is unusable, the bubbles it missed are retried in smaller
batches, and a single bubble that still fails falls back to a plain-text
translate pass. The orchestrator is thread-agnostic and provider-agnostic —
Sakura, Qwen, Claude and OpenAI all run this same flow.

This replaces ``PLAN.md``'s per-bubble chain of three sequential QA passes
(see ``docs/PROGRESS.md`` "PLAN.md drift").
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from ..errors import TranslationError
from ..models.enums import SourceLang, TargetLang
from ..models.translation import GlossaryEntry, GlossaryHit, PageContext, QAIssue
from ..providers.translation.base import TranslationProvider
from .page import (
    DraftLine,
    PageItem,
    build_page_review_prompt,
    build_page_translate_prompt,
    format_issues,
    group_issues,
    parse_glossary_entries,
    parse_page_review,
    parse_page_translation,
)
from .skills import SkillLibrary, default_skill_library

logger = logging.getLogger(__name__)

# Flagged bubbles get this many re-translations before being flagged for review.
MAX_TRANSLATE_RETRIES = 1
# Confidence given to a bubble translated by the plain-text fallback.
FALLBACK_CONFIDENCE = 0.5
# Without a review pass, a bubble the model itself rates below this is flagged.
LOW_CONFIDENCE = 0.5
# Confidence cap when the reviewer's reply is not JSON (verdict unknown).
UNPARSEABLE_REVIEW_CONFIDENCE = 0.4


@dataclass(slots=True)
class OrchestratedTranslation:
    """Outcome of the orchestrator for one region."""

    text: str
    confidence: float
    needs_review: bool = False
    review_reasons: tuple[str, ...] = ()
    glossary_terms_used: tuple[str, ...] = ()


@dataclass(slots=True)
class PageTranslation:
    """Outcome of :meth:`TranslationOrchestrator.translate_page`.

    Attributes:
        regions: One result per input region id.
        glossary: Glossary candidates the model proposed for this page.
    """

    regions: dict[int, OrchestratedTranslation] = field(default_factory=dict)
    glossary: list[GlossaryEntry] = field(default_factory=list)


@dataclass(slots=True)
class _ReviewOutcome:
    issues: dict[int, list[QAIssue]]
    confidence: float


class TranslationOrchestrator:
    """Drives page translation + optional page review over one provider.

    Args:
        provider: The LLM backend used for every call.
        skills: Skill prompts; defaults to the bundled library.
        temperature: Sampling temperature for translate calls (review is 0).
        page_review: Whether :meth:`translate_page` runs the review pass by
            default. The pipeline service turns it on for cloud providers.
    """

    def __init__(self, provider: TranslationProvider, *,
                 skills: SkillLibrary | None = None,
                 temperature: float = 0.1,
                 page_review: bool = False) -> None:
        self.provider = provider
        self.skills = skills or default_skill_library()
        self.temperature = temperature
        self.page_review = page_review

    # --- public API -------------------------------------------------------
    def translate_page(self, items: Sequence[PageItem], *,
                       source_lang: SourceLang, target_lang: TargetLang,
                       glossary_hits: Sequence[GlossaryHit] = (),
                       review: bool | None = None,
                       first_seen: str = "") -> PageTranslation:
        """Translate all dialogue bubbles of one page together.

        Args:
            items: The page's dialogue bubbles, in reading order.
            source_lang: Source language (Japanese).
            target_lang: Target language (EN or ZH).
            glossary_hits: Canonical translations the model must use.
            review: Run the page review pass; None uses :attr:`page_review`.
            first_seen: ``first_seen`` metadata for proposed glossary entries.

        Returns:
            A result for every item (blank items get an empty translation)
            and the page's glossary candidates.

        Raises:
            TranslationError: If a translate call fails. A failed review or
                retry call does not raise: the drafts are kept, unverified,
                at low confidence.
        """
        review = self.page_review if review is None else review
        result = PageTranslation()
        live = [item for item in items if item.text.strip()]
        for item in items:
            if not item.text.strip():
                result.regions[item.region_id] = OrchestratedTranslation(
                    text="", confidence=1.0)
        if not live:
            return result

        raw_glossary: list[dict] = []
        drafts = self._translate_items(live, source_lang, target_lang,
                                       glossary_hits, raw_glossary)
        failing: dict[int, list[QAIssue]] = {}
        review_confidence: dict[int, float] = {}
        if review:
            try:
                outcome = self._review(live, drafts, target_lang, glossary_hits)
            except TranslationError as exc:
                # The drafts are good; only the check failed (timeout, rate
                # limit). Keep them as an unverified, low-confidence pass.
                logger.warning("Page review failed; keeping unreviewed drafts: %s", exc)
                outcome = _ReviewOutcome(issues={},
                                         confidence=UNPARSEABLE_REVIEW_CONFIDENCE)
            review_confidence = dict.fromkeys(drafts, outcome.confidence)
            failing = outcome.issues
            for _ in range(MAX_TRANSLATE_RETRIES):
                if not failing:
                    break
                try:
                    failing, retried_confidence = self._retry(
                        live, drafts, failing, source_lang, target_lang,
                        glossary_hits, raw_glossary)
                except TranslationError as exc:
                    # Keep the reviewed drafts; the flagged bubbles stay flagged.
                    logger.warning("Retry after review failed: %s", exc)
                    break
                review_confidence.update(retried_confidence)

        for item in live:
            result.regions[item.region_id] = self._finish(
                item, drafts[item.region_id], failing.get(item.region_id),
                review_confidence.get(item.region_id), review, glossary_hits)
        result.glossary = parse_glossary_entries(raw_glossary, first_seen=first_seen)
        return result

    def translate_sfx(self, ocr_text: str, *, target_lang: TargetLang
                      ) -> OrchestratedTranslation:
        """Single lightweight pass for SFX (naturalness only, no review)."""
        if not ocr_text.strip():
            return OrchestratedTranslation(text="", confidence=1.0)
        system = self.skills.sfx_system_prompt(target_lang)
        user = (f"Translate this sound effect into {target_lang.value}. "
                f"Return only the translated SFX, no notes.\n\n{ocr_text}")
        text = self.provider.complete(system, user, temperature=self.temperature)
        return OrchestratedTranslation(text=text.strip(), confidence=0.8)

    # --- translate --------------------------------------------------------
    def _translate_items(self, items: Sequence[PageItem], source_lang: SourceLang,
                         target_lang: TargetLang,
                         glossary_hits: Sequence[GlossaryHit],
                         raw_glossary: list[dict], *,
                         context_texts: Sequence[str] = (),
                         feedback: Mapping[int, str] | None = None
                         ) -> dict[int, DraftLine]:
        """Translate ``items`` in one JSON call, retrying what it misses.

        Ids missing from the reply are retried as a smaller batch; if nothing
        usable came back the batch is split in half; a single bubble that
        still fails uses the plain-text fallback. Glossary items found along
        the way are appended to ``raw_glossary``.
        """
        system = self.skills.translate_system_prompt(source_lang, target_lang)
        user = build_page_translate_prompt(
            items, source_lang=source_lang, target_lang=target_lang,
            glossary_hits=glossary_hits, context_texts=context_texts,
            feedback=feedback)
        raw = self.provider.complete(system, user, temperature=self.temperature,
                                     json_mode=True)
        parsed = parse_page_translation(raw, (item.region_id for item in items))
        drafts, found_glossary = parsed if parsed is not None else ({}, [])
        raw_glossary.extend(found_glossary)
        missing = [item for item in items if item.region_id not in drafts]
        if not missing:
            return drafts
        logger.debug("Page translation missed %d of %d bubbles",
                     len(missing), len(items))

        if len(items) == 1:
            item = items[0]
            drafts[item.region_id] = self._fallback_line(
                item, source_lang, target_lang, glossary_hits, context_texts,
                (feedback or {}).get(item.region_id))
            return drafts
        others = tuple(item.text for item in items if item.region_id in drafts)
        batches = ([missing] if len(missing) < len(items)
                   else [missing[:len(missing) // 2], missing[len(missing) // 2:]])
        for batch in batches:
            batch_context = tuple(context_texts) + others + tuple(
                item.text for item in missing if item not in batch)
            drafts.update(self._translate_items(
                batch, source_lang, target_lang, glossary_hits, raw_glossary,
                context_texts=batch_context, feedback=feedback))
        return drafts

    def _fallback_line(self, item: PageItem, source_lang: SourceLang,
                       target_lang: TargetLang,
                       glossary_hits: Sequence[GlossaryHit],
                       context_texts: Sequence[str], feedback: str | None
                       ) -> DraftLine:
        """Translate one bubble as plain text, for models that fail at JSON."""
        ctx = PageContext(page_index=0, source_lang=source_lang.value,
                          target_lang=target_lang.value,
                          sibling_texts=tuple(context_texts),
                          glossary_hits=tuple(glossary_hits),
                          char_limit=item.char_limit)
        system = self.skills.translate_system_prompt(source_lang, target_lang)
        user = _build_translate_prompt(item.text, source_lang, target_lang, ctx,
                                       feedback)
        text = self.provider.complete(system, user, temperature=self.temperature)
        return DraftLine(text=text.strip(), confidence=FALLBACK_CONFIDENCE,
                         note="plain-text fallback")

    # --- review -----------------------------------------------------------
    def _review(self, items: Sequence[PageItem], drafts: Mapping[int, DraftLine],
                target_lang: TargetLang, glossary_hits: Sequence[GlossaryHit]
                ) -> _ReviewOutcome:
        """Run one review call over ``items``; returns issues by region."""
        system = "\n\n".join([
            self.skills.qa_checklist(),
            self.skills.context_clues(),
            self.skills.target_grammar(target_lang),
            self.skills.naturalness(target_lang),
        ])
        user = build_page_review_prompt(items, drafts, target_lang=target_lang,
                                        glossary_hits=glossary_hits)
        raw = self.provider.complete(system, user, temperature=0.0, json_mode=True)
        verdict = parse_page_review(raw)
        if verdict is None:
            # Weak local LLM produced non-JSON: treat as a low-confidence pass
            # rather than blocking (PLAN.md risk register).
            logger.debug("Page review returned non-JSON; treating as low-confidence")
            return _ReviewOutcome(issues={}, confidence=UNPARSEABLE_REVIEW_CONFIDENCE)
        return _ReviewOutcome(
            issues=group_issues(verdict, (item.region_id for item in items)),
            confidence=verdict.confidence)

    def _retry(self, live: Sequence[PageItem], drafts: dict[int, DraftLine],
               failing: Mapping[int, list[QAIssue]], source_lang: SourceLang,
               target_lang: TargetLang, glossary_hits: Sequence[GlossaryHit],
               raw_glossary: list[dict]
               ) -> tuple[dict[int, list[QAIssue]], dict[int, float]]:
        """Re-translate the flagged bubbles with feedback, then review them.

        Updates ``drafts`` in place. Returns the issues still open and the new
        review confidence for the retried bubbles.
        """
        flagged = [item for item in live if item.region_id in failing]
        feedback = {
            item.region_id: (f'previous translation "{drafts[item.region_id].text}". '
                             + format_issues(failing[item.region_id]))
            for item in flagged}
        context = tuple(item.text for item in live if item.region_id not in failing)
        drafts.update(self._translate_items(
            flagged, source_lang, target_lang, glossary_hits, raw_glossary,
            context_texts=context, feedback=feedback))
        outcome = self._review(flagged, drafts, target_lang, glossary_hits)
        return outcome.issues, dict.fromkeys(failing, outcome.confidence)

    # --- result -----------------------------------------------------------
    @staticmethod
    def _finish(item: PageItem, draft: DraftLine, issues: list[QAIssue] | None,
                review_confidence: float | None, reviewed: bool,
                glossary_hits: Sequence[GlossaryHit]) -> OrchestratedTranslation:
        """Combine a bubble's draft and review verdict into its result."""
        confidence = draft.confidence
        if review_confidence is not None:
            confidence = min(confidence, review_confidence)
        reasons: tuple[str, ...] = ()
        if not draft.text:
            reasons = ("empty_translation",)
        elif issues:
            reasons = tuple(f"{issue.type.value}: {issue.detail}" for issue in issues)
        elif not reviewed and draft.confidence < LOW_CONFIDENCE:
            reasons = (f"low_confidence: {draft.note or 'model was unsure'}",)
        terms = tuple(h.entry.target_text for h in glossary_hits
                      if h.entry.target_text and h.entry.target_text in draft.text)
        return OrchestratedTranslation(
            text=draft.text, confidence=confidence, needs_review=bool(reasons),
            review_reasons=reasons, glossary_terms_used=terms)


def _build_translate_prompt(ocr_text: str, source_lang: SourceLang,
                            target_lang: TargetLang, ctx: PageContext,
                            feedback: str | None) -> str:
    """User prompt for the plain-text, one-bubble fallback pass."""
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
        lines.append(f"Revise to fix these issues:\n{feedback}")
    lines.append(f"Text to translate:\n{ocr_text}")
    lines.append("Return only the translated line, with no quotes or notes.")
    return "\n\n".join(lines)
