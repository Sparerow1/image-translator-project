# Offline operation and graceful model fallback

## What it does

The app runs **end-to-end without any model downloads or network** (with
Settings → "Download models on first use" off, or when offline), and never
pops an error dialog just because a high-quality upstream model isn't
installed. When the user's selected detector or restorer can't load (missing
weights or heavy deps), the pipeline automatically falls back to a built-in
**weightless OpenCV** provider and shows a small status note instead of
failing the job. Translation failures (e.g. no LLM server configured) flag the
affected region for review rather than aborting.

This means: import images → Translate → you get detected regions, OCR text
(Japanese via Inksight OCR or MangaOCR), cleared bubbles, and an exported image, even on a
fresh machine with no GPU and no model weights.

## How it's implemented

- **Weightless providers**
  - `OpenCVDetector` (`providers/detection.py`, id `opencv`) — speech-bubble
    detection (Otsu threshold → flood-fill page background → keep enclosed
    bubble interiors with text). Real region boxes, no weights; finds ~15–30
    dialogue bubbles per manga page. Open/borderless narration and SFX are not
    detected, and its boxes are loose. Used when CTD is unavailable.
  - `OpenCVInpaintRestorer` (`providers/restoration.py`, id `opencv_inpaint`)
    — `cv2.inpaint` text removal, no weights.
- **When Inksight OCR falls back:** its weights are missing or damaged, or `onnxruntime` isn't
  installed. It falls back to **MangaOCR**, which has no fallback: if that is unavailable too
  the job fails with `PipelineError("OCR unavailable: …")` (the EasyOCR
  fallback was removed with Korean support on 2026-12-09).
- **When CTD falls back:** downloads turned off and weights not cached; the
  download fails (offline, timeout, dropped connection, disk error); the
  checksum doesn't match; or OpenCV can't load the file. All of these raise
  `ModelLoadError` (`providers/weights.py`, `CTDDetector._load`).
- **When Inksight 4 (`det_v4`) falls back:** its weights file is missing, is the
  wrong file, or can't be loaded. It falls back to **CTD** first (which may
  download), then to OpenCV.
- **When LaMa falls back:** the same download cases, plus torch not
  installed, or an inference error such as GPU out of memory
  (`ProviderUnavailableError`). The rest of the job then uses OpenCV
  inpainting.
- **Fallback ids** live in `registry/builtin.py`
  (`detector_fallbacks(model_id)`, `FALLBACK_DETECTOR = "opencv"`, `FALLBACK_RESTORER = "opencv_inpaint"`).
- **Graceful fallback** in `pipeline/orchestrator.py`: `_detect()` / `_inpaint()`
  catch `ProviderUnavailableError` / `ModelLoadError` from the selected model,
  create the registered fallback via the registry, emit a `StageResult` note,
  and reuse the fallback for the rest of the run. If the *selected* model is
  already the OpenCV fallback, the error propagates as `PipelineError` (no
  fallback loop).
- **Quiet GPU probe** (`compute/backend.py` `_cuda_is_available()`): probes
  `torch.cuda.is_available()` with warnings suppressed and exceptions caught,
  so an old/unusable GPU driver falls back to CPU without the noisy torch
  UserWarning.
- **Translation failures** are caught per page in `_translate_dialogue`
  (and per SFX region in `_translate_sfx`) and flagged `needs_review` (empty
  translation, original text kept), so a missing LLM server/key does not
  crash the job. A failed *review* call keeps the page's drafts.

See `docs/reference/image_translator/providers.md`,
`docs/reference/image_translator/compute.md`,
`docs/reference/image_translator/pipeline.md`.

## Configuration

- Defaults: detector `ctd`, restorer `lama_manga` (big-LaMa; PLAN.md still
  says `lama_mpe`, see D5); the
  OpenCV providers are **alternates/fallbacks**, also directly selectable in
  Settings (the detector is shown as "Basic").
- CTD needs no extra install: its weights download on first use (Settings
  toggle `allow_model_downloads`). Restoration models will need the
  `[restore]` extra (PyTorch, already present with `[ocr-manga]`).

## Testing

- `tests/unit/test_opencv_providers.py` — OpenCV detector finds regions /
  infers orientation / blank → none; inpaint clears masked text, preserves
  unmasked pixels, both telea/ns methods.
- `tests/integration/test_pipeline_fallback.py` — pipeline falls back to
  OpenCV and completes with a note; no fallback loop when OpenCV itself is
  selected and fails; real `CTDDetector` with downloads off, and with a failed
  download (the "Downloading…" note comes first, then the fallback note).
- `tests/unit/test_compute_and_registry.py::test_gpu_probe_does_not_leak_cuda_warning`.

## Status

Complete & tested. The OpenCV providers are intentionally lower-fidelity than
CTD/LaMa — they exist so the app always works. CTD (2026-12-13) and
big-LaMa (2026-12-14) are both wired.
