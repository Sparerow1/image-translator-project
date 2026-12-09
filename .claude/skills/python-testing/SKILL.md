---
name: python-testing
description: Write unit, integration, and end-to-end tests for this project with pytest and pytest-qt — mocking model/provider dependencies, pipeline-stage integration tests with sample images, and UI smoke tests. Use whenever writing or updating tests, or when satisfying the build-and-test rule.
---

# Python Testing (pytest)

Implements the testing requirements from `.claude/rules/build-and-test.md`.
Layout follows `tests/` (with `tests/fixtures/`); the app
package adds `tests/unit/`, `tests/integration/`, `tests/e2e/`.

## Layout & markers

```
tests/
├── unit/            # pure logic, no IO, fast
├── integration/     # multi-stage pipeline, fixture images, mocked providers
├── e2e/             # full app flow incl. UI, pytest-qt
└── fixtures/        # small sample images (full pages: samples/ja/)
```

`pyproject.toml`:
```toml
[tool.pytest.ini_options]
markers = [
    "integration: multi-stage pipeline tests",
    "e2e: full app/UI flow, slower",
]
addopts = "-ra"
```

Run subsets: `pytest tests/unit`, `pytest -m "not e2e"` for fast loop,
`pytest` for everything before calling a task done.

## Unit tests

- Target pure functions/classes from `python-backend` and
  `python-code-quality`: region geometry math, furigana-region filtering,
  glossary lookup formatting, config (de)serialization, QA retry-policy
  logic, confidence-threshold routing.
- One assertion concept per test; descriptive names:
  `test_furigana_regions_excluded_from_ocr_crop`, not `test_crop_2`.
- Use `pytest.mark.parametrize` for orientation (horizontal/vertical),
  target language (ZH/EN) variants.

```python
def test_furigana_regions_excluded_from_ocr_crop(sample_page_regions):
    main, furigana = sample_page_regions
    crops = build_ocr_crops([main, furigana])
    assert furigana.id not in {c.region_id for c in crops}
```

## Mocking model/provider dependencies

Never load real model weights or hit real network/cloud APIs in unit or
integration tests.

```python
class FakeOCRProvider:
    def __init__(self, text_by_region: dict[str, str]) -> None:
        self._text = text_by_region

    def recognize(self, crop, *, strip_furigana: bool = False) -> OCRResult:
        return OCRResult(text=self._text[crop.region_id], confidence=0.95)

class FakeTranslationProvider:
    def translate(self, text, *, source_lang, target_lang, context):
        return TranslationResult(text=f"[{target_lang}] {text}", confidence=0.9)
```

- Register fakes with `ModelRegistry` in test fixtures (`conftest.py`), or
  construct `PipelineOrchestrator`/`TranslationOrchestrator` directly with
  fakes injected — this is why `python-backend` requires `Protocol`-based
  interfaces.
- For `ComputeBackend.is_available()` fallback logic, test with a fake
  backend reporting `False` and assert the registry falls back to CPU.
- Cloud providers (`ClaudeProvider`/`OpenAIProvider`): test request
  construction and response parsing against recorded/fixture responses, not
  live calls. Never put real API keys in tests or fixtures.

## Integration tests (pipeline stages)

- Run real detect → crop → OCR with small fixture images from
  `samples/ja/`,
  but with **fake translation/restoration providers** (network/heavy-model
  free) unless specifically testing those stages.
- Assert on structure, not exact pixel/text output where models are
  upstream/non-deterministic: region counts within expected range,
  orientation tags present, furigana filtered for JA vertical samples,
  confidence fields populated.
- Provider/registry resolution: assert `ModelRegistry.available()` returns
  expected sets for CPU-only vs. CUDA-available fake `ComputeBackend`s.

```python
@pytest.mark.integration
def test_manga_vertical_pipeline_strips_furigana(sample_image_ja_vertical):
    regions = CTDDetector().detect(sample_image_ja_vertical)
    crops = build_ocr_crops(regions)
    assert all(not c.is_furigana for c in crops)
```

## End-to-end tests (pytest-qt)

- Install/use `pytest-qt` (`qtbot` fixture). Construct `MainWindow` with
  fake providers/registry injected via dependency injection (see
  `python-backend`/`pyside6-ui`) — no real model downloads in CI.

```python
@pytest.mark.e2e
def test_full_translation_flow(qtbot, tmp_path, fake_registry, sample_image_ja_vertical):
    window = MainWindow(registry=fake_registry)
    qtbot.addWidget(window)

    window.open_image(sample_image_ja_vertical)
    window.set_content_type("manga")  # locks source lang to JA
    window.start_translation(target_lang="en")

    qtbot.waitUntil(lambda: window.last_job_finished, timeout=10_000)

    output = tmp_path / "out.png"
    window.export_current(output)
    assert output.exists()
    assert window.canvas.region_count() > 0
```

- E2E tests assert on **outcomes** (file written, region count > 0,
  translated text non-empty, no error dialog shown) — not internal
  pixel-perfect rendering.
- Mark slow/full-pipeline E2E as `@pytest.mark.e2e`; keep at least one
  smoke E2E fast enough to run routinely (fake providers throughout).

## Fixtures (`conftest.py`)

- `sample_image_ja_vertical`, `sample_image_ja_horizontal`,
  `sample_image_ko_horizontal`, etc. — load from the existing sample
  directories; copy to `tests/fixtures/` only if a *small, cropped* version
  is needed for speed.
- `fake_registry` — `ModelRegistry` pre-populated with fake
  detector/OCR/translation/restorer for every stage.
- `tmp_path` (pytest builtin) for any file output — never write into
  sample directories from tests.

## Coverage expectations

- New pipeline stage or provider: unit tests for its logic +
  integration test through `ModelRegistry` + fallback behavior.
- New UI feature: at least one `pytest-qt` test exercising the
  user-visible interaction (click, drag, signal emission) with fakes.
- Bug fix: regression test reproducing the bug, written first if practical.

## Anti-patterns

| Avoid | Do instead |
|-------|------------|
| Downloading real model weights in tests | `ModelRegistry` + fakes via DI |
| Asserting exact OCR/translation text from real models | Assert structure/non-emptiness/confidence fields |
| One mega `test_everything.py` | Split by unit/integration/e2e and by component |
| `@pytest.mark.skip` to unblock CI | Fix or `xfail` with a tracked reason |
| Tests that write into `samples/` or other repo dirs | Use `tmp_path` |
