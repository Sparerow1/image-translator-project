# `image_translator/pipeline/`

## Overview

The `PipelineOrchestrator` (`PLAN.md` "Architecture") and its stage helpers.
Thread-agnostic plain callables; the UI runs them on a QThread.

## `orchestrator.py`

### `StageResult`
- Progress event: `stage`, `percent`, `page_index`, `message`, optional
  `region` (a `TranslatedRegion` preview).

### `JobState`
- Mutable per-job state across the review pause: `job`, `models`, `pages`,
  `result`.

### `PipelineOrchestrator`
- Constructed with `registry`, `compute`, `translation`
  (`TranslationOrchestrator`), optional `workspace`, `crop_config`,
  `typeset_engine`.
- `create_state(job, models)` — build `Page`s (no heavy work).
- `run(job, models)` — full pipeline (generator of `StageResult`).
- `run_pre_review(state)` — detect→crop→ocr→translate; fills
  `state.pages[*].translated`. `_crop_config_for(ocr)` disables vertical-crop
  rotation for OCR engines that read vertical natively (MangaOCR). Per page
  builds `PageContext` (siblings, glossary hits, char limit), translates each
  region, then incrementally updates the glossary (`propose_glossary` →
  `workspace.propose`). Before the first page it yields the detector's
  `download_notice()` (if the provider has one and it returns text) as a
  `StageResult` message, via `_download_notice(provider)`.
- `resume_post_review(state)` — restore→typeset→export; sets `state.result`.
- Model resolution via the registry (`models.detector`, `models.ocr`,
  `models.restorer`).
- **Graceful fallback**: `_detect()` / `_inpaint()` catch
  `ProviderUnavailableError` / `ModelLoadError` from the selected
  detector / restorer and retry via the registry's fallback
  (`FALLBACK_DETECTOR` `opencv`, `FALLBACK_RESTORER` `opencv_inpaint`, from
  `registry/builtin.py`), emitting a user-visible `StageResult` note.
- `_run_ocr(ocr, page) -> dict[int, OCRResult]` — recognizes every crop; an
  unavailable engine raises `PipelineError("OCR unavailable: …")` (no OCR
  fallback). If the selected model already is
  the fallback (or none is registered), it raises `PipelineError` (no loop).
  Per-region translation failures are flagged for review rather than crashing.

## `cropper.py`

- `CropConfig` (padding, normalize height, vertical rotate).
- `crop_region(image, region, config)` — pad + (vertical) rotate.
- `build_ocr_crops(image, regions, config)` — one crop per region, **furigana
  never emitted**.
- `build_restoration_mask(image, regions)` — L-mode mask incl. furigana ink.

## `furigana.py`

- `FuriganaConfig` (enabled, size ratio 0.55, x offset 40).
- `is_furigana_column(main, candidate, config)`,
  `partition_furigana(main, candidates, config)`.

## `export.py`

- `export_image(image, path, *, jpeg_quality)` — PNG/JPG by suffix;
  unsupported → `PipelineError`.
- `output_path_for(source, output_dir, *, suffix="_translated")`.
