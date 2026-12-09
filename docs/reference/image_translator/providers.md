# `image_translator/providers/`

## Overview

Concrete implementations of the swappable stage protocols. Each is created
via `ModelRegistry`; heavy deps are lazy-imported and raise
`ProviderUnavailableError` when absent, so the app imports without them.

## `base.py` (protocols)

- `TextDetector.detect(image) -> list[TextRegion]`
- `OCRProvider.recognize(crop) -> OCRResult`
- `Restorer.inpaint(image, mask) -> Image`

## `detection.py`

- `CTDDetector` (default) — lazy upstream weights under `models/detection/`;
  forward pass not yet wired
  (raise `ProviderUnavailableError`/`ModelLoadError` with a clear message).
- `OpenCVDetector(min_area_ratio, max_area_ratio, min_dark_frac, max_dark_frac,
  min_solidity, min_side_px, dark_threshold)` — **weightless, offline**
  speech-bubble detector: Otsu threshold → flood-fill the page background from
  the borders → keep enclosed white bubble interiors filtered by size, dark-ink
  fraction, and solidity. Orientation from aspect ratio; manga reading order
  (top-to-bottom, right-to-left). The pipeline's automatic detection fallback;
  finds the dialogue bubbles but not open/borderless narration or SFX.
- `FakeDetector(region_count, orientation, with_furigana)` — deterministic
  bands; attaches furigana columns for vertical JA.

## `ocr.py`

- `MangaOCRProvider(device)` — **wired** to `manga-ocr`; the only real OCR
  engine; `handles_vertical=True`. Raises `ProviderUnavailableError` if
  `manga-ocr` is not installed.
- `FakeOCRProvider(text_by_region)` — deterministic.
- `canonicalize_ocr_punctuation(text)` — shared OCR output postprocess for dash,
  wave, quote, and repeated `!` / `?` variants. It is applied to provider
  outputs without changing provider selection.

## `restoration.py`

- `LaMaMPERestorer` (default), `AOTRestorer`, `LaMaRestorer` — lazy upstream;
  forward pass not yet wired.
- `OpenCVInpaintRestorer(mask_dilate_px, radius, method)` — **weightless,
  offline** `cv2.inpaint` (Telea/NS). The pipeline's automatic restoration
  fallback.
- `FakeRestorer` — composites white over the mask (offline-safe).

## `translation/`

- `base.TranslationProvider` — `is_available()`,
  `complete(system, user, *, temperature, json_mode) -> str`.
- `FakeTranslationProvider(responder=...)` — scriptable; default echoes
  `[tag] text` and returns passing QA JSON.
- `OpenAIProvider` / `ClaudeProvider` — cloud; keys via `keyring_store`;
  `complete()` builds messages and parses content (Claude joins text blocks;
  json_mode nudges Claude, sets `response_format` for OpenAI).
- `SakuraProvider` (OpenAI-compatible local endpoint), `OllamaProvider`
  (Qwen 2.5), `TransformersProvider` (in-process) — local; `is_available()`
  fails fast.
