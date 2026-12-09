# Detection, crop, and furigana stripping

## What it does

Finds text regions on each page (`TextDetector`), crops each region for OCR,
and — for Japanese vertical manga — **strips furigana** (the smaller secondary
reading columns) so OCR sees only the main kanji/kana and translations are not
polluted with duplicated readings (`PLAN.md` "Furigana handling").

## How it's implemented

- **Detection** — `image_translator/providers/detection.py`: `CTDDetector`
  (default, lazy upstream weights),
  `OpenCVDetector` (weightless **speech-bubble** detection, works offline — the
  automatic fallback when CTD weights are missing; finds ~15–30 bubbles per
  manga page), and `FakeDetector` (deterministic, for tests). Detectors attach
  `furigana_regions` to vertical JA `TextRegion`s.

- **Crop rotation** — vertical regions are rotated for horizontal-only
  recognizers, but **not** for MangaOCR (`handles_vertical=True`), which reads
  vertical text natively; the orchestrator's `_crop_config_for` selects this.
- **Crop** — `image_translator/pipeline/cropper.py`: `build_ocr_crops()`
  emits one `RegionCrop` per region and **never** emits a crop for a furigana
  sub-region (the strip happens at crop time, not by mutating detector
  output). Vertical regions are rotated so horizontal recognizers can read
  them. `build_restoration_mask()` masks both main and furigana ink for
  inpainting.
- **Furigana heuristic** — `image_translator/pipeline/furigana.py`:
  `is_furigana_column()` / `partition_furigana()` classify a candidate column
  as furigana by narrow width ratio + small horizontal offset
  (`size_ratio_threshold=0.55`, `x_offset_max_px=40`, `PLAN.md` registry).

See `docs/reference/image_translator/providers.md` and
`docs/reference/image_translator/pipeline.md`.

## Configuration

- `CropConfig` (padding, normalize height, vertical rotate).
- `FuriganaConfig` (enabled, size ratio, x offset).
- Detector model id via `AppConfig.models.detector` / Settings dialog.

## Testing

- `tests/unit/test_furigana.py` — column classification (narrow/wide/far/
  disabled) and partition.
- `tests/unit/test_cropper.py` — one crop per region, furigana excluded from
  OCR crops, vertical rotation, furigana included in restoration mask.
- `tests/integration/test_pipeline.py::test_vertical_manga_strips_furigana_before_ocr`.

## Status

Crop + furigana + mask + the weightless `OpenCVDetector`: **complete &
tested** (app detects regions offline). Higher-fidelity CTD
inference is scaffolded but not wired — the pipeline falls back to
`OpenCVDetector` automatically (see `docs/features/offline-fallback.md`,
`docs/PROGRESS.md`).
