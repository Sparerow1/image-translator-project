# Restoration and typesetting

## What it does

After translation, **restoration** clears the original text out of bubbles
(inpainting using the detection mask), then **typesetting** renders the
translated text back into each region, approximating the original lettering
(`PLAN.md` "High-fidelity typesetting").

## How it's implemented

- **Restoration** — `image_translator/providers/restoration.py`:
  - `LaMaMangaRestorer` (default, since 2026-12-14): the anime-manga
    big-LaMa model redraws the art where text was erased: screentone,
    hair, speed lines and backgrounds, not just a blur. Weights (206 MB, MIT)
    download on the first job ("Downloading the LaMa inpainting model…") and
    are checksum-verified. It works on crops around each erased area: the
    mask is grown 8 px, each crop gets 64 px of context, and the result is
    blended across a further 3 px so seams don't show. Speed on the samples
    is ~0.6–1.5 s/page on a GPU (RTX 3060 laptop) and ~7–14 s/page on CPU.
  - `OpenCVInpaintRestorer` (weightless `cv2.inpaint`, works offline): the
    automatic fallback when LaMa can't run (downloads off, no torch,
    download failure, GPU out of memory). Fine inside white bubbles, smudgy
    over art.
  - `FakeRestorer` (white-fills; deterministic). The mask comes from
  `pipeline/cropper.build_restoration_mask()`.
- **What gets erased (since 2026-12-14):**
  - **Only text ink, not whole boxes**, when the detector provides a pixel
    mask. CTD's `seg` output becomes `Page.text_mask`. Each region keeps only
    the ink inside its box, so bubble outlines, screentone and nearby art
    survive. On the 32 `samples/ja/` pages this erases ~4% of each page,
    against ~13% for CTD boxes and ~59% for the old OpenCV boxes. White
    bubbles come out clean; text over art is erased with far less smearing.
  - **Only regions that get a translation**
    (`PipelineOrchestrator._regions_to_clear`, the same set the typesetter
    draws). Untranslated SFX, failed translations and text the user cleared
    in review keep their original Japanese, so no empty bubbles. A box moved
    in review erases the ink under its new position.
  - **Whole-box fallback:** boxes with no ink in the mask, and all boxes
    from detectors without a mask (OpenCV, after a CTD failure).
  - The restorer grows the mask itself (`OpenCVInpaintRestorer`: 6 px); the
    builder doesn't dilate, so the two never add up.
- **Typesetting** — `image_translator/typeset/`:
  - `font_analyzer.analyze_region()` → `StyleProfile` (ink color, outline,
    weight) from the source crop.
  - `layout.layout_text()` fits text into the bbox: horizontal greedy wrap +
    binary-search font size; vertical CJK columns right-to-left. `FontResolver`
    prefers a bundled TTF/OTF under `resources/fonts/`, else Pillow's scalable
    default.
  - `engine.TypesetEngine.render_page()` composites the laid-out text onto the
    restored page, with an outline when the original had one.
  - `engine.estimate_char_limit()` feeds soft per-bubble length hints back to
    the translator.

See `docs/reference/image_translator/typeset.md` and
`docs/reference/image_translator/providers.md`.

## Configuration

- `AppConfig.models.restorer`; Settings dropdown from the registry.
- Restoration params on the restorer: `LaMaMangaRestorer` `mask_dilate_px=8`,
  `mask_blur_px=3`, `inpaint_size=1024`, `crop_margin_px=64`;
  `OpenCVInpaintRestorer` `mask_dilate_px=6`.
- Settings → "Download models on first use" also covers LaMa.
- Typeset font size range `[8, 48]`, min margin 4px (`layout.py`).
- Drop a CJK font into `image_translator/resources/fonts/` for full glyph
  coverage.

## Testing

- `tests/unit/test_typeset_and_export.py` — layout within size range, smaller
  box → smaller font, vertical columns, char-limit estimate, style analysis
  (dark ink on light bg), PNG/JPG export, unsupported-format error.
- `tests/integration/test_pipeline.py` — restore→typeset→export produces a
  non-empty output file.
- `tests/unit/test_cropper.py` — pixel-mask erase: ink only, ink outside
  regions ignored, clipping, no-ink/noise → whole box, furigana per box,
  shape mismatch, off-page boxes.
- `tests/integration/test_restoration_mask.py` — through the orchestrator:
  ink-only erase, untranslated SFX kept, review-cleared text kept, moved box,
  maskless detector, CTD failing mid-job.
- `tests/integration/test_ctd_real.py` — real CTD: pixel mask stays inside
  boxes and is < 60% of box fill; OpenCV inpaint lightens erased strokes and
  leaves the page untouched away from them.
- `tests/e2e/test_app_flow.py::test_clearing_a_translation_in_review_keeps_original_text`.
- `tests/unit/test_lama_restorer.py` — mask growth, crop planning (merge
  rule, no snowballing), model inputs (padding, ranges), scaled path,
  paste-back never beyond the feather band, overlapping crops reading the
  page filled so far, feather weights, error mapping, download notice.
- `tests/integration/test_lama_real.py` — the real big-LaMa on a sample page
  (strokes cleared, rest untouched) and the full CTD + LaMa pipeline (skips
  without weights/torch/samples).

## Status

Mask (pixel-level with CTD, since 2026-12-14) + typeset + export + the
weightless `OpenCVInpaintRestorer`: **complete & tested** (app restores +
typesets offline). Text over textured art still looks smudgy with
`cv2.inpaint`; big-LaMa (wired 2026-12-14) fixes that. Known issues: a dark
title badge can come out as a dark bar; CPU-only machines take ~7–14 s/page.
When LaMa is unavailable the pipeline falls back to
`OpenCVInpaintRestorer` automatically (see `docs/features/offline-fallback.md`,
`docs/PROGRESS.md`).
