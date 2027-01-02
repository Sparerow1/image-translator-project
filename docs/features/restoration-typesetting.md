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
    are checksum-verified. **Text on one flat colour, such as a white bubble, is
    painted over without the model (since 2027-01-02, `fill_plain`):** faster,
    and cleaner, as LaMa sometimes leaves smudges or invents lines there. On
    the 32 samples that is 71 % of the erased text. For the rest, LaMa works on crops around each erased area: the
    mask is grown 8 px, each crop gets 64 px of context, and the result is
    blended across a further 3 px so seams don't show. Speed on the samples
    was ~0.6–1.5 s/page on a GPU (RTX 3060 laptop) with LaMa for everything. On
    the CPU, 7 sample pages now take 2.3 s each on average (0.9–6.2 s)
    instead of 8.5 s.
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
    weight) from the source crop, with the restored crop as background. Text
    gets a contrasting halo (white around dark text) only when the restored
    background would make it hard to read; text in a plain bubble is drawn
    without one.
  - `fonts.find_font()` picks a font per target language. No fonts ship
    with the app. The order is:
    1. a font in `resources/fonts/`;
    2. a preferred installed font: Microsoft YaHei, Noto Sans CJK SC,
       WenQuanYi… for Chinese; Segoe UI, Arial, Noto Sans, DejaVu Sans…
       for English (they include the macrons of names like Shin'ichirō);
    3. Pillow's built-in font, which is Latin only.
  - `layout.layout_text()` tidies the text first (Unicode spaces → spaces,
    `\n` starts a new line), then fits it into the bbox:
    - horizontal: greedy wrap + binary-search font size, measured as it is
      drawn, so the last line stays inside the box;
    - vertical: CJK columns right to left.
  - `engine.TypesetEngine.render_page()` composites the laid-out text onto
    the restored page.
  - If no font can draw the target language, the job tells the user: the
    typeset stage emits a notice and `JobResult.notices` keeps it. The
    window adds it to the "Done" message.
  - `engine.estimate_char_limit()` feeds soft per-bubble length hints back
    to the translator.

See `docs/reference/image_translator/typeset.md` and
`docs/reference/image_translator/providers.md`.

## Configuration

- `AppConfig.models.restorer`; Settings dropdown from the registry.
- Restoration params on the restorer: `LaMaMangaRestorer` `mask_dilate_px=8`,
  `mask_blur_px=3`, `inpaint_size=1024`, `crop_margin_px=64`,
  `plain_tolerance=16` (-1 sends all text to LaMa);
  `OpenCVInpaintRestorer` `mask_dilate_px=6`.
- Settings → "Download models on first use" also covers LaMa.
- Typeset font size range `[8, 48]`, min margin 4px (`layout.py`).
- Fonts: Chinese needs an installed CJK font. Windows always has one
  (Microsoft YaHei). On Linux, install one, e.g. `fonts-noto-cjk` or
  `fonts-wqy-microhei`. Alternatively, put a `.ttf`/`.otf`/`.ttc` in
  `image_translator/resources/fonts/`. Restart the app after installing a
  font: lookups are cached per run.

## Testing

- `tests/unit/test_typeset_and_export.py` — layout within size range, smaller
  box → smaller font, vertical columns, drawn text stays inside its box and
  centered, too-long text still wrapped, char-limit estimate, style analysis
  (dark ink on light bg), PNG/JPG export, unsupported-format error.
- `tests/unit/test_typeset_fonts.py` — covers:
  - glyph coverage;
  - font lookup order (bundled, preferred, Linux subfolders, fonts lacking
    CJK or macron letters, non-font files);
  - `FontResolver` and engine font choice per language, and the
    missing-font notice;
  - Chinese drawn as glyphs, not boxes;
  - halo colour and the background-clash rule;
  - English on a plain bubble drawn with no stroke;
  - text normalization and `\n` line breaks.

  Tests build a tiny TrueType font with fontTools (`make_font` fixture). An
  autouse `font_dirs` fixture hides the machine's installed fonts.
- `tests/integration/test_pipeline.py` — restore→typeset→export produces a
  non-empty output file. A Chinese job without a CJK font warns the user
  once and still exports; with one it warns nothing.
- `tests/e2e/test_app_flow.py::test_chinese_job_*` — the missing-font notice
  reaches the window's "Done" message, and there is no notice when a CJK
  font exists.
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
- `tests/unit/test_lama_restorer.py` — the plain fill (bubbles, art close by, partly
  masked letters, tolerance), mask growth, crop planning (merge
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
title badge can come out as a dark bar; page numbers can be partly erased.
Typesetting fonts (2026-12-15): Chinese no longer renders as boxes, and
English is no longer drawn bold. Known issue: the last line of a tightly
fitted box can run past its bottom edge (the layout and drawing measure
line height differently).
When LaMa is unavailable the pipeline falls back to
`OpenCVInpaintRestorer` automatically (see `docs/features/offline-fallback.md`,
`docs/PROGRESS.md`).
