---
name: python-backend
description: Write good Python backend/pipeline code for this Japanese manga translator — PipelineOrchestrator, ModelRegistry, provider interfaces (detection/OCR/translation/restoration), ComputeBackend, TranslationOrchestrator (multi-agent + RAG), SeriesWorkspace. Use when implementing or modifying any non-UI service, pipeline stage, provider, or model-loading code.
---

# Python Backend (Image Translator Pipeline)

Backend = everything in `PipelineOrchestrator` → `ModelRegistry` →
`Provider layer` → `TranslationOrchestrator` → `SeriesWorkspace` per
`PLAN.md`'s architecture diagram. UI never touches these directly except
through `services/` (see `pyside6-ui`). General style: `python-code-quality`.

## Core interfaces (define as `Protocol` or ABC)

```python
from typing import Protocol
from pathlib import Path

class TextDetector(Protocol):
    def detect(self, image: Image) -> list[TextRegion]: ...

class OCRProvider(Protocol):
    def recognize(self, crop: Image, *, strip_furigana: bool = False) -> OCRResult: ...

class TranslationProvider(Protocol):
    def translate(self, text: str, *, source_lang: str, target_lang: str,
                   context: TranslationContext) -> TranslationResult: ...

class Restorer(Protocol):
    def inpaint(self, image: Image, mask: Image) -> Image: ...

class ComputeBackend(Protocol):
    name: str
    def is_available(self) -> bool: ...
    def to_device(self, model: Any) -> Any: ...
```

- Every stage implementation (CTDDetector, MangaOCR, SakuraProvider,
  LaMaMangaRestorer, etc.) implements exactly one of these — no stage class
  reaches into another stage's internals.
- New implementations register with `ModelRegistry`, never hardcoded into
  `PipelineOrchestrator`.

## ModelRegistry

```python
class ModelRegistry:
    """Maps (stage, model_id) -> factory, with availability checks."""

    def register(self, stage: Stage, model_id: str, factory: ModelFactory) -> None: ...
    def available(self, stage: Stage, compute: ComputeBackend) -> list[str]: ...
    def create(self, stage: Stage, model_id: str, compute: ComputeBackend) -> Any: ...
```

- Lazy-load weights — `create()` downloads/loads on first use, not at
  registry construction (app startup must stay fast, per
  `README.md` / `PLAN.md` "download on first run").
- `available()` filters by what's actually usable on the current
  `ComputeBackend` (e.g. hide CUDA-only models when only CPU is present) —
  the UI's model dropdowns (`pyside6-ui` Settings) call this, never a static
  list.
- Every model (upstream weights, or any future replacement such as a cloud
  inpainter) registers through the same API — swapping a model is a
  registry entry, not a code change to `PipelineOrchestrator`.

## PipelineOrchestrator

- One method per pipeline stage (`detect`, `crop`, `ocr`, `translate`,
  `restore`, `typeset`, `export`), each pure-ish: takes the previous stage's
  output + config, returns the next stage's input. This is what
  `python-testing` integration tests exercise stage-by-stage.
- Stream progress via a callback/iterator (`Iterator[StageResult]`) rather
  than a single blocking call — `pyside6-ui`'s `PipelineWorker` consumes
  this to emit `progress`/`region_ready` signals.
- Review step is a **pause point**: orchestrator must support
  running detect→ocr→translate, yielding control back (for the optional
  review UI), then resuming restore→typeset→export with possibly-edited
  regions — don't bake "review" in as a special-cased branch; model it as
  "stop after stage N, resume from stage N+1 with updated state."
- Furigana handling (Manga): detection output for vertical JP regions
  includes a `furigana_regions: list[TextRegion]` alongside the main text
  region; OCR runs on the main region only, furigana regions are dropped
  before crop/OCR per `PLAN.md`. Implement this filter in `crop`, not by
  mutating detector output.

## TranslationOrchestrator (multi-agent + RAG)

Per `PLAN.md`: translate → context QA → grammar QA → naturalness QA, same
underlying model, plus `SeriesWorkspace` (ChromaDB) for per-series glossary.

```python
class TranslationOrchestrator:
    def __init__(self, provider: TranslationProvider,
                 skills: SkillLibrary, workspace: SeriesWorkspace) -> None: ...

    def translate_region(self, ocr_text: str, *, target_lang: str,
                          page_context: PageContext) -> TranslatedRegion:
        glossary_hits = self.workspace.lookup(ocr_text, target_lang)
        draft = self.provider.translate(ocr_text, context=..., glossary=glossary_hits)
        for qa_pass in (self._context_qa, self._grammar_qa, self._naturalness_qa):
            draft = qa_pass(draft, page_context)
        return draft
```

- Each QA pass returns a structured result matching the **QA subagent
  output JSON schema** in `PLAN.md` — include `confidence` so
  `pyside6-ui`'s ReviewPanel can surface low-confidence regions (see
  "Confidence thresholds" in `PLAN.md`).
- QA / retry policy from `PLAN.md` governs how many retries per QA failure
  before falling back to flagging for manual review — implement as
  explicit, testable retry logic (max attempts as a constant/config), not
  an open-ended loop.
- `SkillLibrary` loads bundled read-only `skills.md` files — treat these as
  static resources (load once, cache), not per-call file reads.
- `SeriesWorkspace`: one ChromaDB collection per series, separate
  glossaries per target language (ZH/EN). Writes (new glossary terms) go
  through an explicit API the review UI can call — don't auto-write from
  the QA pipeline without a defined confidence gate.

## Providers (local + cloud)

- `SakuraProvider`, `OllamaProvider` (Qwen 2.5), `TransformersProvider`:
  local — check model/server availability in `is_available()`, fail fast
  with a clear `ProviderUnavailableError` (caught by UI, see
  `pyside6-ui`) rather than hanging.
- `ClaudeProvider` (Sonnet default), `OpenAIProvider`: cloud — read API
  keys via `keyring` (per `python-code-quality`); never log request/response
  bodies containing user content at INFO+ (DEBUG only, and scrub keys).
- All providers: implement timeouts and retries with backoff for
  network/cloud calls; local providers don't need network retries but do
  need "model not loaded yet" handling.
- Provider selection: `auto` picks by target language (Sakura for ZH,
  Ollama for EN; Claude/OpenAI as user-selected alternatives) — resolve via
  `ModelRegistry`/config, not `if lang == "ja"` scattered through the
  pipeline.

## ComputeBackend

- `CPUBackend` always available; `CUDABackend`/`ROCmBackend` check
  hardware+driver availability in `is_available()` and the registry/UI fall
  back to CPU automatically when unavailable — this fallback path needs a
  test (see `.claude/rules/build-and-test.md`).
- Don't import `torch`/CUDA-specific modules at module load time in files
  that must work CPU-only — import inside the backend implementation so a
  missing CUDA install doesn't break CPU-only runs.

## Concurrency

- Backend code itself should be **thread-agnostic** — `PipelineOrchestrator`
  methods are plain callables; `pyside6-ui` decides to run them on a
  `QThread`. Don't import `PySide6` in `services/`/pipeline code.
- For batch jobs (1–10 images), process sequentially by default; only
  parallelize stages if a stage is CPU-bound and GPU is idle — and make
  this configurable, not hardcoded, since GPU memory is often the
  constraint.

## Anti-patterns

| Avoid | Do instead |
|-------|------------|
| `PipelineOrchestrator` importing concrete model classes directly | Go through `ModelRegistry` |
| Hardcoding language → provider mapping in pipeline code | Config/registry-driven selection |
| Loading model weights at import time | Lazy load in `create()`/first use |
| Mixing Qt imports into `services/`/pipeline modules | Keep backend Qt-free; UI adapts via signals |
| Silent QA pass-through on low confidence | Explicit threshold + flag for review per `PLAN.md` |
