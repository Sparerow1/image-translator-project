# Translation pipeline (page-level + optional review)

## What it does

Translates each page's dialogue into the target language (ZH or EN) **one
page at a time** (roadmap step 6, `docs/DECISIONS.md` D6):

1. **One JSON call per page.** All dialogue bubbles go in together, in
   reading order, with the series glossary hits and a soft length hint per
   bubble. The model sees the whole scene, so it can work out who is speaking
   and fill in omitted subjects consistently. The reply holds a translation,
   a confidence and an optional note per bubble, plus glossary candidates
   (names, places, jargon) for the series workspace.
2. **Optional page review** (one call). The model checks every bubble at once
   for context, grammar and naturalness and names the bubbles with problems.
   Those bubbles are re-translated **once** with the feedback, then reviewed
   again. Any still failing are flagged for the Review UI; export is never
   blocked.
3. **SFX** regions (when SFX translation is on) take their own single short
   naturalness pass and are not part of the page call.

Calls per page: **1** with review off, **2** with review on, **4** when the
review flags something. Before step 6 the app made 5–9 calls *per bubble*.

**Review default:** `auto` = on for cloud providers (Claude, OpenAI), off for
local models (Sakura, Ollama, transformers), where the extra call costs more
time. Settings → *Translation review pass* can force `on` or `off`.

**Low confidence:** a bubble the model itself rates below 0.5 (typically
unreadable OCR), or returns empty, is flagged whether or not a review ran, even
if the review passes it. The flag adds no extra calls.

**Weak-model safety:** if a reply's JSON is unusable, the bubbles it missed
are retried in a smaller batch; if nothing came back the batch is split in
half; a single bubble that still fails is translated with a plain-text
prompt (confidence 0.5). An unparseable or failed review call keeps the
drafts as an unverified pass (confidence 0.4). Odd JSON shapes never crash
the job. If the translate call itself fails (server down, no key), every
dialogue bubble on the page is flagged `translation_error` and keeps its
original text.

## How it's implemented

- `image_translator/translation/orchestrator.py` —
  `TranslationOrchestrator.translate_page` (+ `page_review` flag),
  `translate_sfx`; batch-split/fallback in `_translate_items`, review and
  retry in `_review`/`_retry`, per-bubble result in `_finish`.
- `image_translator/translation/page.py` — prompt builders and tolerant
  parsers (`build_page_translate_prompt`, `parse_page_translation`,
  `parse_glossary_entries`, `build_page_review_prompt`, `parse_page_review`).
- `image_translator/translation/skills.py` — bundled read-only skill prompts
  (`grammar/{ja,zh,en}.md`, `naturalness/{zh,en}.md`, `context_clues.md`,
  `rules/qa_checklist.md`). Translate calls use source + target grammar,
  context clues and naturalness; the review call uses the QA checklist plus
  context clues, target grammar and naturalness.
- `image_translator/pipeline/orchestrator.py` — `_translate_page` builds the
  `PageItem`s, merges glossary hits, keeps SFX separate, and writes the
  page's glossary candidates to the workspace.
- `image_translator/models/translation.py` — `QAResult.from_json` (review
  verdict), glossary models.
- Providers — `image_translator/providers/translation/` (`complete()`
  protocol). Cloud providers read keys via `keyring_store`; Claude's
  `max_tokens` default is 4096 so a page of JSON fits.
- Wiring — `services/pipeline_service.py`: `build_translation_provider`
  (`auto` → Sakura for ZH, Ollama for EN), `build_translation_orchestrator`
  and `page_review_enabled`.

See `docs/reference/image_translator/translation.md`,
`docs/reference/image_translator/pipeline.md` and
`docs/reference/image_translator/providers.md`.

## Configuration

- `AppConfig.providers` — `provider`, `claude_model` (default
  `claude-sonnet-4-6`), `openai_model` (default `gpt-4o`), local/cloud
  temperatures, `page_review` (`auto` | `on` | `off`, default `auto`).
- Glossary hits and soft per-bubble char limits (`estimate_char_limit`) are
  added to the page prompt by the pipeline.

## Testing

- `tests/unit/test_translation_qa.py` — one call per page; `max_chars`;
  review pass and confidence cap; review default from the orchestrator;
  flagged bubble retried alone with feedback; persistent failure flags only
  that bubble; unknown review ids ignored; unparseable/failed review keeps
  drafts; failed retry keeps the flag; low self-confidence flagged with
  review off, and with review on even if it passes; missing ids retried; batch split sizes `[4,2,1,1,2,1,1]`;
  plain-text fallback; empty fallback flagged; glossary injection, terms used
  and candidates; blank bubbles; provider errors; odd review JSON; SFX pass.
- `tests/unit/test_page_prompts.py` — prompt contents and parser tolerance
  (ids, confidences, non-string fields, prose around JSON).
- `tests/integration/test_page_translation.py` — through the pipeline: one
  translate call per page, SFX outside the page call, provider error flags
  the page and export still runs, review flag reaches `JobResult`, glossary
  from page 1 used on page 2 (real `SeriesWorkspace`).
- `tests/integration/test_review_pause_and_service.py` — provider selection;
  `page_review` setting → orchestrator for each provider/setting pair.
- `tests/e2e/test_app_flow.py` — review flag shown as ⚠ in the review
  panel, then export; Settings review-pass choice.
- `tests/unit/test_cloud_providers.py` — OpenAI/Claude request construction
  and parsing (mocked clients), Claude token limit.

## Status

Complete & tested with fake and mocked-cloud providers (2026-12-14). Not yet
run against a live Sakura/Ollama/Claude/OpenAI model: real models' JSON
reliability and the quality gain from page context are unmeasured. Known
follow-ups are in `docs/PROGRESS.md` "Remaining work".
