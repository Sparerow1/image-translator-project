# `image_translator/translation/`

## Overview

The multi-agent `TranslationOrchestrator` (`PLAN.md` Rounds 16–17) and the
bundled `SkillLibrary`. Provider-agnostic — drives any `TranslationProvider`.

## `orchestrator.py`

### `OrchestratedTranslation`
- Result: `text`, `confidence`, `needs_review`, `review_reasons`,
  `qa_results`, `glossary_terms_used`.

### `TranslationOrchestrator`
- `__init__(provider, *, skills=None, temperature=0.1)`.
- `translate_region(ocr_text, *, region_id, source_lang, target_lang,
  page_context) -> OrchestratedTranslation` — primary translate pass, then
  sequential QA (context→grammar→naturalness); on any failure, **one** retry
  with structured feedback; still failing → `needs_review`. Empty text
  short-circuits.
- `translate_sfx(ocr_text, *, target_lang)` — single naturalness pass.
- `propose_glossary(ocr_text, translation, *, source_lang, target_lang,
  first_seen="") -> list[GlossaryEntry]` — LLM entity extraction; tolerant of
  empty/non-JSON output.
- Module constant `MAX_TRANSLATE_RETRIES = 1`.

## `skills.py`

### `SkillLibrary`
- Loads/caches bundled prompts under `resources/skills/`:
  `source_grammar(lang)`, `target_grammar(lang)`, `naturalness(lang)`,
  `context_clues()`, `qa_checklist()`, and composed
  `translate_system_prompt()` / `sfx_system_prompt()`.
- `default_skill_library()` — process-wide cached instance.
