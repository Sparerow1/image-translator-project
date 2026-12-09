# Translation pipeline (multi-agent + QA)

## What it does

Translates each page's dialogue regions into the target language (ZH or EN)
using a **same-model multi-agent** workflow (`PLAN.md` Rounds 16–17): a
primary translate pass followed by three sequential QA subagent passes —
**context → grammar → naturalness** — with **one auto-retry** on any QA
failure, then flagging the region for review if it still fails. SFX regions
(when enabled) take a single lightweight naturalness pass and skip the QA
chain. The same orchestrator runs for every provider (Sakura, Ollama,
Claude, OpenAI, transformers).

## How it's implemented

- `image_translator/translation/orchestrator.py` — `TranslationOrchestrator`
  (`translate_region`, `translate_sfx`, `propose_glossary`). Retry count is
  `MAX_TRANSLATE_RETRIES = 1`. QA JSON is parsed tolerantly; non-JSON from a
  weak local model degrades to a low-confidence soft pass rather than
  blocking.
- `image_translator/translation/skills.py` — `SkillLibrary` loads the bundled
  read-only prompts under `image_translator/resources/skills/`
  (`grammar/{ja,zh,en}.md`, `naturalness/{zh,en}.md`, `context_clues.md`,
  `rules/qa_checklist.md`), cached once.
- `image_translator/models/translation.py` — `QAResult.from_json`,
  `QAIssue`, `PageContext`, glossary models.
- Providers — `image_translator/providers/translation/` (`complete()`
  protocol). Cloud providers read keys via `keyring_store`.
- Wiring — `services/pipeline_service.py` resolves the provider per **target**
  language: `auto` → Sakura for ZH (Sakura is a JA→ZH-only model) and Ollama
  (general model, Qwen 2.5 by default) for EN.

See `docs/reference/image_translator/translation.md` and
`docs/reference/image_translator/providers.md`.

## Configuration

- `AppConfig.providers` — provider name, `claude_model` (default
  `claude-sonnet-4-6`), `openai_model` (default `gpt-4o`), local/cloud
  temperatures.
- Glossary hits and soft per-bubble char limits are injected into the
  translate prompt by the pipeline (`estimate_char_limit`).

## Testing

- `tests/unit/test_translation_qa.py` — all-pass, one-retry-then-pass,
  persistent-failure-flags-review, glossary injection, empty-text
  short-circuit, glossary proposal parsing.
- `tests/unit/test_skills.py` — all skill files load; prompt composition.
- `tests/unit/test_cloud_providers.py` — OpenAI/Claude request construction
  + response parsing (mocked clients, no network).
- `tests/integration/test_review_pause_and_service.py` — provider selection
  (auto local default by language; explicit cloud).

## Status

Complete & tested (with fake + mocked-cloud providers). Live local/cloud
calls require the relevant extras + running servers/keys.
