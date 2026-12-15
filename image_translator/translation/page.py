"""Prompts and parsers for page-level translation (roadmap step 6).

A page is translated in **one JSON call**: every dialogue bubble goes in, in
reading order, and one JSON object comes back with a translation per bubble
plus any new glossary candidates. An optional **page review** call checks all
bubbles at once (context, grammar, naturalness) and names the ones to retry.

This module holds only the pure parts (prompt text, JSON parsing) so they can
be tested without a provider; :class:`~image_translator.translation.
orchestrator.TranslationOrchestrator` drives the calls.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from ..models.enums import SourceLang, TargetLang
from ..models.translation import (
    EntryType,
    GlossaryEntry,
    GlossaryHit,
    QAIssue,
    QAResult,
)

# First line of each page prompt. Real models read it as a header; the fake
# provider uses it to tell the two JSON tasks apart.
PAGE_TRANSLATE_TASK = "TASK: translate_page"
PAGE_REVIEW_TASK = "TASK: review_page"

# Used when a model leaves out (or garbles) its own confidence for a line.
DEFAULT_LINE_CONFIDENCE = 0.7


@dataclass(frozen=True, slots=True)
class PageItem:
    """One dialogue bubble sent to the page translator.

    Attributes:
        region_id: The region's id; the model must echo it back.
        text: OCR text of the bubble.
        char_limit: Soft length hint from the typesetter, if known.
    """

    region_id: int
    text: str
    char_limit: int | None = None


@dataclass(frozen=True, slots=True)
class DraftLine:
    """The model's translation of one bubble, before review."""

    text: str
    confidence: float
    note: str = ""


def build_page_translate_prompt(items: Sequence[PageItem], *,
                                source_lang: SourceLang, target_lang: TargetLang,
                                glossary_hits: Sequence[GlossaryHit] = (),
                                context_texts: Sequence[str] = (),
                                feedback: Mapping[int, str] | None = None) -> str:
    """Build the user prompt for one page-translation call.

    Args:
        items: Bubbles to translate, in reading order.
        source_lang: Source language (Japanese).
        target_lang: Target language (EN or ZH).
        glossary_hits: Canonical translations the model must use.
        context_texts: Other bubbles on the page, shown for context only (used
            when retrying a subset of the page).
        feedback: Reviewer feedback per region id, for a retry.

    Returns:
        The prompt. Its last line is the input JSON.
    """
    lines = [
        PAGE_TRANSLATE_TASK,
        f"Source language: {source_lang.value}",
        f"Target language: {target_lang.value}",
        "Translate every speech bubble below. They come from one comic page, "
        "in reading order: use the other bubbles to work out who is speaking, "
        "omitted subjects and tone.",
    ]
    if glossary_hits:
        lines.append("Glossary (you must use these canonical translations):\n"
                     + _format_glossary(glossary_hits))
    if context_texts:
        lines.append("Other bubbles on this page, for context only (do not "
                     "translate them):\n" + "\n".join(f"- {t}" for t in context_texts))
    if feedback:
        lines.append("A reviewer found problems in your previous translation. "
                     "Fix them:\n" + "\n".join(f"- id {rid}: {text}"
                                               for rid, text in feedback.items()))
    lines.append(
        "Respond with one JSON object only, no prose:\n"
        '{"regions": [{"id": 0, "translation": "...", "confidence": 0.0, '
        '"note": ""}], "glossary": [{"source_text": "...", "target_text": "...", '
        '"entry_type": "character|nickname|setting|jargon", "confidence": 0.0}]}\n'
        "- Include every input id exactly once.\n"
        "- \"confidence\" is how sure you are of that line, 0.0-1.0; use "
        "\"note\" to say why when you are unsure.\n"
        "- \"max_chars\" is a soft length hint for the bubble.\n"
        "- \"glossary\" lists proper nouns on this page (character names, "
        "nicknames, places, recurring jargon) with your translation; leave it "
        "empty if there are none.")
    payload = {"regions": [_item_payload(item) for item in items]}
    lines.append("Bubbles:\n" + json.dumps(payload, ensure_ascii=False))
    return "\n\n".join(lines)


def parse_page_translation(raw: str, expected_ids: Iterable[int]
                           ) -> tuple[dict[int, DraftLine], list[dict]] | None:
    """Parse a page-translation response.

    Tolerant by design: lines with unknown ids, blank translations or bad
    fields are dropped (the caller retries the missing ids), and a missing or
    invalid confidence becomes :data:`DEFAULT_LINE_CONFIDENCE`.

    Args:
        raw: The provider's response text.
        expected_ids: Region ids that were sent.

    Returns:
        ``(drafts by region id, raw glossary items)``, or None if the response
        holds no JSON object with a ``regions`` list.
    """
    data = parse_json_object(raw)
    if data is None or not isinstance(data.get("regions"), list):
        return None
    wanted = set(expected_ids)
    drafts: dict[int, DraftLine] = {}
    for item in data["regions"]:
        if not isinstance(item, dict):
            continue
        region_id = _region_id(item.get("id"))
        text = _text(item.get("translation"))
        if region_id is None:
            continue
        if region_id not in wanted or region_id in drafts or not text:
            continue
        drafts[region_id] = DraftLine(
            text=text, confidence=_confidence(item.get("confidence")),
            note=_text(item.get("note")))
    glossary = data.get("glossary")
    raw_glossary = [g for g in glossary if isinstance(g, dict)] \
        if isinstance(glossary, list) else []
    return drafts, raw_glossary


def parse_glossary_entries(raw_items: Iterable[dict], *, first_seen: str = ""
                           ) -> list[GlossaryEntry]:
    """Turn raw glossary items from a page response into entries.

    Items missing a source or target, or with an unknown ``entry_type``, are
    skipped. The caller applies the confidence/conflict gate
    (:meth:`SeriesWorkspace.propose`).
    """
    entries: list[GlossaryEntry] = []
    seen: set[tuple[str, str]] = set()
    for item in raw_items:
        source = _text(item.get("source_text"))
        target = _text(item.get("target_text"))
        if not source or not target or (source, target) in seen:
            continue
        try:
            entry_type = EntryType(str(item.get("entry_type") or "character"))
        except ValueError:
            continue
        seen.add((source, target))
        entries.append(GlossaryEntry(
            source_text=source, target_text=target, entry_type=entry_type,
            confidence=_confidence(item.get("confidence"), default=0.0),
            first_seen=first_seen))
    return entries


def build_page_review_prompt(items: Sequence[PageItem],
                             drafts: Mapping[int, DraftLine], *,
                             target_lang: TargetLang,
                             glossary_hits: Sequence[GlossaryHit] = ()) -> str:
    """Build the user prompt for one page-review call.

    The reviewer checks all three aspects at once and answers in the
    ``PLAN.md`` QA JSON schema, naming the bubble of each issue.
    """
    lines = [
        PAGE_REVIEW_TASK,
        f"Target language: {target_lang.value}",
        "Review every translated bubble below against its source. Your "
        "assigned aspects are all three: context (faithful, glossary terms "
        "used), grammar and naturalness. Report each problem as one issue "
        "with the bubble's id as region_id; do not report bubbles that are "
        "fine.",
    ]
    if glossary_hits:
        lines.append("Glossary:\n" + _format_glossary(glossary_hits))
    lines.append(
        "Respond with one JSON object only, no prose:\n"
        '{"pass": true, "issues": [{"region_id": 0, "type": '
        '"context|grammar|naturalness", "detail": "...", "suggested_fix": '
        '"..."}], "confidence": 0.0}')
    payload = {"regions": [
        {"id": item.region_id, "source": item.text,
         "translation": drafts[item.region_id].text}
        for item in items if item.region_id in drafts]}
    lines.append("Bubbles:\n" + json.dumps(payload, ensure_ascii=False))
    return "\n\n".join(lines)


def parse_page_review(raw: str) -> QAResult | None:
    """Parse a page-review response; None if it holds no JSON object.

    Issues without a ``region_id`` get ``-1`` so the caller ignores them.
    """
    data = parse_json_object(raw)
    if data is None:
        return None
    return QAResult.from_json(data, default_region_id=-1)


def group_issues(result: QAResult, region_ids: Iterable[int]
                 ) -> dict[int, list[QAIssue]]:
    """Group a review's issues by region, keeping only ``region_ids``."""
    wanted = set(region_ids)
    grouped: dict[int, list[QAIssue]] = {}
    for issue in result.issues:
        if issue.region_id in wanted:
            grouped.setdefault(issue.region_id, []).append(issue)
    return grouped


def format_issues(issues: Sequence[QAIssue]) -> str:
    """One-line feedback for a bubble, fed back into the retry prompt."""
    parts = []
    for issue in issues:
        fix = f" Suggested: {issue.suggested_fix}" if issue.suggested_fix else ""
        parts.append(f"[{issue.type.value}] {issue.detail}.{fix}")
    return " ".join(parts)


def parse_json_object(raw: str) -> dict | None:
    """Extract the outermost JSON object from a model's reply.

    Handles code fences and prose around the object; returns None when there
    is no parseable object.
    """
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end < start:
        return None
    try:
        data = json.loads(raw[start:end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _region_id(value: object) -> int | None:
    """An id as an int: ints and digit strings only (not 1.9, not True)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def _text(value: object) -> str:
    """A stripped string field; anything that is not a string counts as blank."""
    return value.strip() if isinstance(value, str) else ""


def _item_payload(item: PageItem) -> dict:
    payload: dict = {"id": item.region_id, "text": item.text}
    if item.char_limit:
        payload["max_chars"] = item.char_limit
    return payload


def _format_glossary(hits: Sequence[GlossaryHit]) -> str:
    return "\n".join(f"- {h.entry.source_text} -> {h.entry.target_text}"
                     for h in hits)


def _confidence(value: object, *, default: float = DEFAULT_LINE_CONFIDENCE) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    if number != number:  # NaN
        return default
    return min(max(number, 0.0), 1.0)
