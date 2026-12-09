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

## Status

Mask + typeset + export + the weightless `OpenCVInpaintRestorer`:
**complete & tested** (app restores + typesets offline). Higher-fidelity
LaMa MPE / AOT / big-LaMa inference not yet wired — the pipeline falls back to
`OpenCVInpaintRestorer` automatically (see `docs/features/offline-fallback.md`,
`docs/PROGRESS.md`).
