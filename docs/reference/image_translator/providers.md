# `image_translator/providers/`

## Overview

Concrete implementations of the swappable stage protocols. Each is created
via `ModelRegistry`; heavy deps are lazy-imported and raise
`ProviderUnavailableError` when absent, so the app imports without them.

## `base.py` (protocols)

- `TextDetector.detect(image) -> list[TextRegion]`
- `MaskingTextDetector.detect_with_mask(image) -> (list[TextRegion],
  np.ndarray)` — optional extension: also returns a page-sized `uint8` text
  mask (255 = ink). CTD implements it; the orchestrator uses it when present.
- `OCRProvider.recognize(crop) -> OCRResult`
- `Restorer.inpaint(image, mask) -> Image`

## `detection.py`

- `CTDDetector(device, confidence_threshold=0.2, nms_threshold=0.35,
  input_size=1024, mask_threshold=0.3, allow_download=True, cache_root=None,
  opener=None)`
  (default, id `ctd`) — runs CTD's **ONNX export through OpenCV `cv2.dnn`**
  (CPU only; no torch). The weights (`weights = CTD_ONNX`) download and are
  SHA-256-checked on the first `detect()` via `weights.ensure_weights`; the
  `cv2.dnn.Net` is then cached on the instance, and load + forward run under a
  lock. Both outputs are used: `blk` → regions, `seg` → page text mask.
  `device` is accepted for factory uniformity but ignored.
  - `detect(image) -> list[TextRegion]` — letterbox → forward → 
    `decode_ctd_blocks` → reading order. Regions are `DIALOGUE`, orientation
    from aspect ratio, `confidence` = block score. Raises `ModelLoadError`
    when weights are unavailable (downloads off, network failure, bad
    checksum, file OpenCV can't load) — the orchestrator then falls back to
    `OpenCVDetector`.
  - `detect_with_mask(image) -> (regions, text_mask)` — same regions as
    `detect()` (which calls it), plus the page text mask decoded from the
    `seg` output with `mask_threshold` (default 0.3). The mask covers all text
    CTD sees, including text outside any region; restoration clips it.
  - `download_notice() -> str | None` — "Downloading the CTD text detector
    (95 MB, first run only)..." if the next `detect()` will download; `None`
    when cached, already loaded, or downloads are off. The orchestrator shows
    it as a progress message.
- `DetV4Detector(device, confidence_threshold=0.3, mask_threshold=0.5,
  cache_root=None)` (id `det_v4`, shown as "Inksight 4") — our own detector
  through `cv2.dnn` (CPU, load and forward under a lock). `detect` /
  `detect_with_mask` return the same things as CTD's; boxes without mask ink are
  dropped. `is_installed(cache_root=None)` checks the weights file's size.
  Raises `ModelLoadError` when the file is missing, wrong or unreadable.
- `has_mask_ink(box, mask) -> bool` — at least `MIN_MASK_PIXELS` (8, in
  `models/regions.py`) marked pixels, counted as `build_restoration_mask` does.
- `letterbox(rgb, size) -> (canvas, scale)` — long side to `size`, pad
  bottom/right with black to a square.
- `decode_ctd_blocks(blk, *, scale, image_size, confidence_threshold,
  nms_threshold, min_side_px=4.0, containment_threshold=0.8)
  -> list[(BBox, score)]` — our own CTD post-processing (written from tensor
  shapes, D3 rule 1). Rows are `cx, cy, w, h, obj, cls0, cls1` in input pixels;
  score = `obj × max(cls)`; threshold → `cv2.dnn.NMSBoxes` → drop boxes ≥80%
  inside a higher-scored box (NMS keeps such nested pairs, which would be
  OCR'd twice) → divide by `scale`, clip to the page, drop slivers. Highest
  score first.
- `seg_to_page_mask(seg, *, scale, image_size, threshold) -> np.ndarray` —
  our own `seg` decoding: cut the letterbox padding (`round(dim × scale)`
  rows/columns are page), resize to the page with linear interpolation, then
  255 where probability > `threshold`. Assumes the `seg` resolution equals the
  letterbox size (true for CTD at 1024).
- `orientation_from_box(box)` — vertical if height > 1.3 × width.
- `sort_reading_order(boxes, page_height)` — 12%-of-page bands top to bottom,
  right to left within a band. Shared by CTD and OpenCV.
- `OpenCVDetector(min_area_ratio, max_area_ratio, min_dark_frac, max_dark_frac,
  min_solidity, min_side_px, dark_threshold)` — **weightless, offline**
  speech-bubble detector: Otsu threshold → flood-fill the page background from
  the borders → keep enclosed white bubble interiors filtered by size, dark-ink
  fraction, and solidity. Orientation from aspect ratio; manga reading order
  (top-to-bottom, right-to-left). The pipeline's automatic detection fallback;
  finds the dialogue bubbles but not open/borderless narration or SFX.
- `FakeDetector(region_count, orientation, with_furigana)` — deterministic
  bands; attaches furigana columns for vertical JA.

## `text_net.py`

Page preparation and decoding for our own detector (NumPy + OpenCV, no torch),
shared with `training/detection/model/inference.py`: `STRIDES`, `SIZE_MULTIPLE`,
`DEFAULT_LONG_SIDE`, `PreparedPage`, `Detections`, `prepare_page`,
`decode_boxes`, `to_page` (described in `docs/reference/training/detection.md`).

## `ocr_net.py`

Block preparation and characters of Inksight OCR (no torch), shared with `training/ocr/model/`:
`STRIDE`, `PAD`/`START`/`END`/`UNKNOWN`, `Vocab`, `prepared_size`, `prepare` (described in
`docs/reference/training/ocr.md`) and `pad(image)`, which adds white right and below up to
multiples of 16.

## `weights.py`

First-run weight download with SHA-256 verification (D3 rule 2; sources in
`THIRD_PARTY_MODELS.md`).

- `WeightSpec(name, filename, subdir, url, sha256, size_bytes)` + `size_mb`.
- `CTD_ONNX` — the pinned CTD file (spike-verified 2026-12-11).
- `DET_V4_ONNX` — Inksight 4. Its `url` is "": never downloaded, and a file that
  fails the check raises `ModelLoadError` but is left in place.
- `BIG_LAMA_MANGA` — the pinned anime-manga big-LaMa file (subdir
  `restoration`, 206 MB, same spike).
- `weight_path(spec, cache_root=None) -> Path` —
  `<models cache>/<subdir>/<filename>`.
- `BUNDLED_MODELS_DIR`, `bundled_path(spec) -> Path | None` — the copy the release
  package ships (`resources/models/<subdir>/`), if it has the expected size.
- `is_cached(spec, cache_root=None) -> bool` — cached or bundled, with the expected size
  (no hashing; used for the download notice).
- `sha256_of(path) -> str`.
- `ensure_weights(spec, *, allow_download=True, cache_root=None, progress=None,
  opener=None) -> Path` — returns a verified path. A bundled file is used first; a
  damaged one is ignored with a warning, never deleted. A cached file is re-hashed;
  a bad one is deleted and re-downloaded. Downloads stream to `<file>.part`,
  hashed on the fly, then `os.replace`d into place. A per-path lock stops two
  jobs downloading the same file at once. **Every** failure (downloads off,
  URL/HTTP/timeout errors incl. a dropped connection, disk errors, checksum
  mismatch) raises `ModelLoadError` and leaves no `.part` file. `progress` is
  called with `(bytes_done, bytes_total)`; `opener` is injected in tests (the
  test suite blocks the real one in `tests/conftest.py`).

## `ocr.py`

- `InksightOCRProvider(device, cache_root)` — our own model and the default, on the CPU with
  ONNX Runtime; `handles_vertical=True`. `is_installed()` checks for the weights file.
  `recognize` returns the text with the average confidence per character; raises
  `ModelLoadError` (weights missing, wrong or unreadable) or `ProviderUnavailableError`
  (no `onnxruntime`).
- `MangaOCRProvider(device)` — **wired** to `manga-ocr`; the fallback; `handles_vertical=True`. Raises `ProviderUnavailableError` if
  `manga-ocr` is not installed.
- `FakeOCRProvider(text_by_region)` — deterministic.
- `canonicalize_ocr_punctuation(text)` — shared OCR output postprocess for dash,
  wave, quote, and repeated `!` / `?` variants. It is applied to provider
  outputs without changing provider selection.

## `restoration.py`

- `LaMaMangaRestorer(device, mask_dilate_px=8, mask_blur_px=3,
  inpaint_size=1024, crop_margin_px=64, plain_tolerance=16,
  allow_download=True, cache_root=None, opener=None)` (default, id `lama_manga`) — anime-manga big-LaMa
  TorchScript (`weights = BIG_LAMA_MANGA`) loaded with `torch.jit.load` on
  `device` (CUDA when available) on the first non-empty `inpaint`; cached on
  the instance; load + inference under a lock.
  - `inpaint(image, mask) -> Image` — first `fill_plain`; for the text that
    is left, `inner = grow_mask(mask,
    mask_dilate_px)`, `outer = grow_mask(mask, mask_dilate_px + mask_blur_px)`
    → `plan_crops(outer, margin=crop_margin_px)` → for each crop, in order,
    run the model on the page *as filled so far* (crops over `inpaint_size`
    on the long side are scaled down and back up; padded to a multiple of 8
    with symmetric padding) and write its output inside `outer` → blend with
    `feather_alpha(inner, outer, mask_blur_px)`. Pixels beyond `outer` are
    never changed. With nothing left for it, the model isn't loaded.
  - Errors: torch missing → `ProviderUnavailableError`; weights unavailable
    → `ModelLoadError` (from `ensure_weights`); `torch.jit.load` failure →
    `ModelLoadError`; inference `RuntimeError` (e.g. CUDA OOM) or
    `torch.jit.Error` → `ProviderUnavailableError`. All make the
    orchestrator fall back to `OpenCVInpaintRestorer`.
  - `download_notice() -> str | None` — "Downloading the LaMa inpainting
    model (206 MB, first run only)..." when a download will happen.
- `fill_plain(rgb, mask, tolerance=16) -> np.ndarray` — paints over text on
  one flat colour, in place, and returns the mask of the text that is left. Text
  grown by each of `PLAIN_MARGINS_PX` (11, 8, 6, 5) in turn is filled with the
  median colour of a 3 px ring around it if no ring pixel differs by more than
  `tolerance`; below 0 nothing is filled.
- `grow_mask(mask, px) -> np.ndarray` — binarize to 0/255 and dilate with
  an elliptical kernel of radius `px`.
- `plan_crops(mask, *, margin, merge_slack=1.0) -> list[Box]` — one crop per
  connected blob (bounding box + `margin`, clipped to the page). Two crops
  merge only if their union is no bigger than `merge_slack ×` their combined
  area, so crops don't snowball into one page-sized crop. Sorted top-down.
- `feather_alpha(inner, outer, blur_px) -> np.ndarray` — blend weights: 1
  inside `inner`, Gaussian-faded across the band, 0 outside `outer`.
- `OpenCVInpaintRestorer(mask_dilate_px, radius, method)` — **weightless,
  offline** `cv2.inpaint` (Telea/NS). The pipeline's automatic restoration
  fallback.
- `FakeRestorer` — composites white over the mask (offline-safe).

## `translation/`

- `base.TranslationProvider` — `is_available()`,
  `complete(system, user, *, temperature, json_mode) -> str`.
- `FakeTranslationProvider(responder=...)` — scriptable; records `calls`.
  Default replies: page translate prompts → every bubble as `[tag] <text>`
  (confidence 0.95, no glossary); page review and other JSON prompts → a
  passing verdict; plain prompts → `[tag] <last prompt line>`.
- `OpenAIProvider` / `ClaudeProvider` — cloud; keys via `keyring_store`;
  `ClaudeProvider(max_tokens=4096)` by default (raised from 1024 so a whole
  page of JSON is not cut off);
  `complete()` builds messages and parses content (Claude joins text blocks;
  json_mode nudges Claude, sets `response_format` for OpenAI).
- `SakuraProvider` (OpenAI-compatible local endpoint), `OllamaProvider`
  (Qwen 2.5), `TransformersProvider` (in-process) — local; `is_available()`
  fails fast.
