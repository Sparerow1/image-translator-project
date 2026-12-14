# Restoration and typesetting

## What it does

After translation, **restoration** clears the original text out of bubbles
(inpainting using the detection mask), then **typesetting** renders the
translated text back into each region, approximating the original lettering
(`PLAN.md` "High-fidelity typesetting").

## How it's implemented

- **Restoration** — `image_translator/providers/restoration.py`:
  `LaMaMPERestorer` (default), `AOTRestorer`, `LaMaRestorer` (lazy upstream),
  `OpenCVInpaintRestorer` (weightless `cv2.inpaint`, works offline — the
  automatic fallback when LaMa weights are missing), and `FakeRestorer`
  (white-fills; deterministic). The mask comes from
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
- Restoration params (`mask_dilate_px`, `inpaint_size`) on the restorer.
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

## Status

Mask (pixel-level with CTD, since 2026-12-14) + typeset + export + the
weightless `OpenCVInpaintRestorer`: **complete & tested** (app restores +
typesets offline). Text over textured art still looks smudgy with
`cv2.inpaint`; that's what big-LaMa (roadmap step 5) is for. Higher-fidelity
LaMa MPE / AOT / big-LaMa inference not yet wired — the pipeline falls back to
`OpenCVInpaintRestorer` automatically (see `docs/features/offline-fallback.md`,
`docs/PROGRESS.md`).
