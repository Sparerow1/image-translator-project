# `image_translator/translation/`

## Overview

Page-level translation (roadmap step 6, `docs/DECISIONS.md` D6): the
`TranslationOrchestrator`, the pure prompt/parse helpers in `page.py`, and
the bundled `SkillLibrary`. Provider-agnostic — drives any
`TranslationProvider` (`complete(system, user, *, temperature, json_mode)`).
Sits between OCR and review in the pipeline; called once per page by
`PipelineOrchestrator._translate_page` (`docs/reference/image_translator/pipeline.md`).

Call budget per page: **1** call with review off; **2** with review on and
nothing flagged; **4** when the review flags bubbles (translate, review,
retry of the flagged bubbles, re-review). Broken JSON adds calls (see
`_translate_items`). SFX regions take one extra plain call each, only when
SFX translation is on.

## `page.py` — prompts and parsers (no provider calls)

### Constants
- `PAGE_TRANSLATE_TASK = "TASK: translate_page"`, `PAGE_REVIEW_TASK =
  "TASK: review_page"` — first line of each prompt. Real models read it as a
  header; `FakeTranslationProvider` uses it to pick its reply.
- `DEFAULT_LINE_CONFIDENCE = 0.7` — used when a reply line has no valid
  confidence.

### `PageItem(region_id, text, char_limit=None)` (frozen)
One dialogue bubble sent to the translator. `char_limit` is the typesetter's
soft hint, sent as `max_chars`.

### `DraftLine(text, confidence, note="")` (frozen)
The model's translation of one bubble, before review.

### `build_page_translate_prompt(items, *, source_lang, target_lang, glossary_hits=(), context_texts=(), feedback=None) -> str`
User prompt for one page call. Bubbles are listed in reading order; glossary
hits are "must use"; `context_texts` are other bubbles shown for context only
(used when retrying a subset); `feedback` maps region id → reviewer feedback.
Asks for `{"regions": [{"id", "translation", "confidence", "note"}],
"glossary": [{"source_text", "target_text", "entry_type", "confidence"}]}`.
The **last line** is the input JSON (`{"regions": [{"id", "text",
"max_chars"?}]}`).

### `parse_page_translation(raw, expected_ids) -> (dict[int, DraftLine], list[dict]) | None`
Parses a reply. Returns None when there is no JSON object with a `regions`
list. Drops lines with an unknown, duplicate (first wins), non-integer or
malformed id (`"--5"`, `"²"`, `1.9`, `true`), and lines whose translation is
blank or not a string. Confidence is clamped to [0, 1]; missing/NaN/invalid →
`DEFAULT_LINE_CONFIDENCE`. Raw glossary items are returned as dicts.

### `parse_glossary_entries(raw_items, *, first_seen="") -> list[GlossaryEntry]`
Builds entries from raw glossary items; skips items with a blank or
non-string source/target or an unknown `entry_type`; dedupes on
(source, target). Missing confidence → 0.0 (never auto-written). The caller
applies the confidence/conflict gate (`SeriesWorkspace.propose`).

### `build_page_review_prompt(items, drafts, *, target_lang, glossary_hits=()) -> str`
User prompt for one review call: source/translation pairs for every drafted
item; the reviewer checks context, grammar and naturalness at once and
answers in the `PLAN.md` QA schema (`pass`, `issues[region_id, type, detail,
suggested_fix]`, `confidence`).

### `parse_page_review(raw) -> QAResult | None`
None when the reply has no JSON object. Issues without `region_id` get `-1`
(ignored by `group_issues`).

### `group_issues(result, region_ids) -> dict[int, list[QAIssue]]`
Issues by region, keeping only ids that were reviewed.

### `format_issues(issues) -> str`
One-line feedback for a bubble (`"[grammar] tense. Suggested: went"`).

### `parse_json_object(raw) -> dict | None`
Outermost `{…}` in a reply (handles code fences and prose); None if missing,
unparseable or not an object.

## `orchestrator.py`

### Constants
- `MAX_TRANSLATE_RETRIES = 1` — flagged bubbles are re-translated once.
- `FALLBACK_CONFIDENCE = 0.5` — bubbles translated by the plain-text fallback.
- `LOW_CONFIDENCE = 0.5` — a bubble the model rates below this is flagged
  `low_confidence: <note>`, even if the review passed it.
- `UNPARSEABLE_REVIEW_CONFIDENCE = 0.4` — confidence when the review reply is
  not JSON or the review call fails.

### `OrchestratedTranslation`
Result per region: `text`, `confidence`, `needs_review`, `review_reasons`,
`glossary_terms_used` (glossary targets that appear in the text).

### `PageTranslation`
`regions: dict[int, OrchestratedTranslation]` (one per input id) and
`glossary: list[GlossaryEntry]` (the page's candidates).

### `TranslationOrchestrator(provider, *, skills=None, temperature=0.1, page_review=False)`
- `page_review` — default for `translate_page(review=None)`. Set by
  `services.pipeline_service.build_translation_orchestrator` from
  `ProviderSettings.page_review` (`auto` → on for Claude/OpenAI).
- `translate_page(items, *, source_lang, target_lang, glossary_hits=(), review=None, first_seen="") -> PageTranslation`
  1. Blank items get `""` (confidence 1.0) without a call.
  2. One JSON translate call for the rest (`_translate_items`).
  3. If review is on: one review call; flagged bubbles are retried once with
     the reviewer's feedback and their previous text (other bubbles shown as
     context), then re-reviewed. Still flagged → `needs_review` with
     `"<type>: <detail>"` reasons. Review confidence caps each bubble's
     confidence (page-wide value; see PROGRESS follow-ups).
  4. Empty final text → `needs_review` (`empty_translation`); own confidence
     below `LOW_CONFIDENCE` → `needs_review` (`low_confidence: …`).

  Raises `TranslationError` only when a **translate** call fails. A failing
  review call keeps the drafts at `UNPARSEABLE_REVIEW_CONFIDENCE`; a failing
  retry call keeps the drafts and the flags.
- `translate_sfx(ocr_text, *, target_lang)` — single plain naturalness pass
  (confidence 0.8). Empty text short-circuits.
- `_translate_items(...)` (internal) — one JSON call; ids missing from the
  reply are retried as a smaller batch; if nothing usable came back the
  batch is split in half; a single bubble that still fails gets
  `_fallback_line` (plain-text prompt with the other bubbles as context,
  confidence `FALLBACK_CONFIDENCE`). Worst case for n bubbles: 2n−1 JSON
  calls + n plain calls.

## `skills.py`

### `SkillLibrary`
- Loads/caches bundled prompts under `resources/skills/`:
  `source_grammar(lang)`, `target_grammar(lang)`, `naturalness(lang)`,
  `context_clues()`, `qa_checklist()`, and composed
  `translate_system_prompt()` / `sfx_system_prompt()`.
- The page review's system prompt is `qa_checklist + context_clues +
  target_grammar + naturalness`.
- `default_skill_library()` — process-wide cached instance.
