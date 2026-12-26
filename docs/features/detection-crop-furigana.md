# Detection, crop, and furigana stripping

## What it does

Finds text regions on each page (`TextDetector`), crops each region for OCR,
and — for Japanese vertical manga — **strips furigana** (the smaller secondary
reading columns) so OCR sees only the main kanji/kana and translations are not
polluted with duplicated readings (`PLAN.md` "Furigana handling").

## How it's implemented

- **Detection** — `image_translator/providers/detection.py`:
  - `CTDDetector` (default) — the comic-text-detector model, run from its ONNX
    export with OpenCV `cv2.dnn` and our own post-processing (no torch, no GPL
    code; `docs/DECISIONS.md` D3). The ~95 MB weights download on the first
    job and are SHA-256-checked (`providers/weights.py`); the status bar shows
    "Downloading the CTD text detector (95 MB, first run only)...". It finds
    tight boxes around bubbles and captions, vertical and horizontal: on the
    32 `samples/ja/` pages it averages ~11 blocks/page at ~1.5 s/page on CPU.
    Settings: confidence 0.2, NMS IoU 0.35, input 1024 px; nested duplicate
    boxes are dropped. Orientation comes from box shape; all blocks are
    tagged `DIALOGUE` (CTD has no SFX class). It also returns a pixel text
    mask (`detect_with_mask`, from its `seg` output) that restoration uses
    to erase only text ink (`docs/features/restoration-typesetting.md`).
  - `DetV4Detector` (id `det_v4`, shown as **Inksight 4**) — our own detector
    (det-v4, round 6; `docs/features/detector-training.md`), run from ONNX with
    `cv2.dnn` on CPU, about 1.2 s/page. Better than CTD at keeping neighbouring
    bubbles apart. A box in which it marks fewer than 8 letter pixels is
    dropped, because the app would erase that box whole. The weights are not
    published: Settings lists it only when
    `~/.cache/image-translator/models/detection/det-v4-round06.onnx` exists
    (SHA-256-checked, never downloaded, never deleted). CTD stays the default.
  - `OpenCVDetector` (shown as **Basic**; weightless **speech-bubble** detection, works offline —
    the automatic fallback when CTD is unavailable; boxes are much looser).
  - `FakeDetector` (deterministic, for tests; attaches `furigana_regions` to
    vertical JA `TextRegion`s).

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
- `AppConfig.allow_model_downloads` / Settings "Download models on first
  use" (default on). Off + CTD not yet downloaded → OpenCV fallback.

## Testing

- `tests/unit/test_ctd_detector.py` — CTD post-processing on hand-built
  tensors (scoring, threshold, NMS, nested boxes, scaling/clipping, slivers),
  letterbox, orientation, reading order; detector wiring with a fake network;
  clear `ModelLoadError`s; download notice.
- `tests/unit/test_det_v4_detector.py` — Inksight 4 with a fake network: empty
  boxes dropped, thresholds, padding, reading order, missing or wrong file.
- `tests/integration/test_det_v4_real.py` — its real weights on a sample page
  (skips without them).
- `tests/unit/test_weights.py` — download, checksum, cache reuse/repair,
  network/dropped-connection/disk failures, downloads off.
- `tests/integration/test_ctd_real.py` — the **real** CTD weights on a
  `samples/ja/` page: regions, crop stage, full pipeline (skips if the
  weights or samples aren't present locally; never downloads).
- `tests/unit/test_furigana.py` — column classification (narrow/wide/far/
  disabled) and partition.
- `tests/unit/test_cropper.py` — one crop per region, furigana excluded from
  OCR crops, vertical rotation, furigana included in restoration mask.
- `tests/integration/test_pipeline.py::test_vertical_manga_strips_furigana_before_ocr`.

## Status

Crop + furigana + mask + `OpenCVDetector` + **CTD (wired 2026-12-13)**:
complete & tested; CTD's pixel mask feeds restoration (2026-12-14). CTD doesn't produce furigana sub-regions, so the furigana
strip only applies where a detector supplies them; no download progress bar
or cancel button.
