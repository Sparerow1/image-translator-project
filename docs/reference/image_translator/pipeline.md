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
  rotation for OCR engines that read vertical natively (both real ones). Per page,
  `_translate_page` sends all dialogue regions to
  `TranslationOrchestrator.translate_page` as `PageItem`s (OCR text +
  `estimate_char_limit` hint) with the per-region glossary hits merged by
  `_merge_hits` (one hit per entry, best score). SFX regions stay out of the
  page call: blank unless `job.translate_sfx`, else one `translate_sfx` pass
  (`_translate_sfx`). A `TranslationError` from the page call flags every
  dialogue region (`translation_error: …`, empty text) via `_to_translated`.
  A reading below `UNSURE_OCR` (0.9) is flagged `unsure_reading: …`, except
  sound effects that aren't translated.
  The page's glossary candidates go to `workspace.propose` right away
  (`_update_glossary(job, entries)`), so later pages see them. Regions keep
  page order, one `translate` `StageResult` each. Before the first page it yields the detector's
  `download_notice()` (if the provider has one and it returns text) as a
  `StageResult` message, via `_download_notice(provider)`.
  `resume_post_review` does the same for the restorer (LaMa) as a
  `restore`-stage message before the first page.
- `resume_post_review(state)` — restore→typeset→export; sets `state.result`.
  On the first page it asks `TypesetEngine.missing_font_notice(target)`. If
  no font can draw the target language, it yields the notice as a
  `"typeset"` `StageResult` and appends it to `JobResult.notices`.
  The restoration mask is `build_restoration_mask(image,
  _regions_to_clear(page), page.text_mask)`.
- `_regions_to_clear(page) -> list[TextRegion]` — the regions whose original
  text is erased: each `page.translated` entry with non-blank translation
  text, using its own (possibly review-edited) region. This is the same set
  the typesetter draws, so a region left untranslated (SFX with
  `translate_sfx` off, a failed translation, text cleared in review) keeps its
  original text instead of becoming an empty bubble.
- `_run_detector(detector, image) -> (regions, text_mask)` — calls
  `detect_with_mask` when the detector has it (CTD, Inksight 4), else `detect` with
  `text_mask=None`. `run_pre_review` stores the mask on `page.text_mask`.
- Model resolution via the registry (`models.detector`, `models.ocr`,
  `models.restorer`).
- **Graceful fallback**: `_detect()` / `_inpaint()` catch
  `ProviderUnavailableError` / `ModelLoadError` from the selected detector /
  restorer and switch to a fallback from `registry/builtin.py`, with a
  user-visible `StageResult` note. `_detect()` is a generator: it tries
  `detector_fallbacks(selected_id)` in order (`det_v4` → `ctd` → `opencv`),
  yields a note and any download message before each one, and returns
  `(regions, text_mask, detector_to_reuse)`. `_inpaint()` uses
  `FALLBACK_RESTORER` (`opencv_inpaint`).
- `_run_ocr(ocr, page, total, selected_id)` — a generator: recognizes every crop, trying
  `ocr_fallbacks(selected_id)` after a note, and returns `(results by region id,
  engine_to_reuse)`. With no engine left it raises `PipelineError("OCR unavailable: …")`.
- For detection and restoration: if the selected model already is
  the fallback (or none is registered), it raises `PipelineError` (no loop).
  Per-region translation failures are flagged for review rather than crashing.

## `cropper.py`

- `CropConfig` (padding, normalize height, vertical rotate).
- `crop_region(image, region, config)` — pad + (vertical) rotate.
- `build_ocr_crops(image, regions, config)` — one crop per region, **furigana
  never emitted**.
- `build_restoration_mask(image, regions, text_mask=None, *,
  min_mask_pixels=8) -> Image` — mode-`L` erase mask (255 = erase). With a
  pixel `text_mask` (page-sized `uint8`, 255 = ink), each region box and
  furigana box gets only the ink inside it; ink outside every box is never
  marked. A box with fewer than `min_mask_pixels` ink pixels, or every box when
  there is no mask (or its shape doesn't match the page), is filled whole.
  Box edges are inclusive, as with the old rectangle fill. No dilation here:
  the restorer grows the mask (`mask_dilate_px`).

## `furigana.py`

- `FuriganaConfig` (enabled, size ratio 0.55, x offset 40).
- `is_furigana_column(main, candidate, config)`,
  `partition_furigana(main, candidates, config)`.

## `export.py`

- `export_image(image, path, *, jpeg_quality)` — PNG/JPG by suffix;
  unsupported → `PipelineError`.
- `output_path_for(source, output_dir, *, suffix="_translated")`.
