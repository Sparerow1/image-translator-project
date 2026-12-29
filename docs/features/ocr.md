# OCR

## What it does

Recognizes the Japanese text in each cropped region. The app is
Japanese-manga-only, so there is a single OCR engine: **MangaOCR**.

## How it's implemented

- `image_translator/providers/ocr.py`:
  - `MangaOCRProvider` (`manga_ocr`, default): kha-white MangaOCR,
    Manga109-s pretrained. **Wired** to the `manga-ocr` library (lazy import
    on first `recognize`). `handles_vertical=True`: it reads vertical text
    natively, so the orchestrator does not pre-rotate its crops
    (`PipelineOrchestrator._crop_config_for`).
  - `FakeOCRProvider`: deterministic id→text map for tests.
  - `canonicalize_ocr_punctuation`: shared output post-process (NFKC,
    dash/wave/quote normalization, repeated `!`/`?` collapse).
- **No OCR fallback.** If MangaOCR is unavailable (`manga-ocr` not installed),
  `PipelineOrchestrator._run_ocr` raises `PipelineError("OCR unavailable: …")`
  and the job fails with that message. Detection and restoration still fall
  back to OpenCV (`docs/features/offline-fallback.md`).

See `docs/reference/image_translator/providers.md`.

## Configuration

- `AppConfig.models.ocr` (default `manga_ocr`); the Settings dialog's single
  **OCR** dropdown is populated from `ModelRegistry.available(Stage.OCR, compute)`.
- Configs saved by older builds are migrated on load: `ocr_manga` becomes
  `ocr`, and removed engines (`paddle_rec_*`, `easyocr_*`, `mit_48px*`) reset
  to `manga_ocr` (`ModelSelection._migrate_legacy` in `config.py`).
- Install: the `ocr-manga` extra (included in `app-all`).

## Testing

- `tests/integration/test_pipeline.py`: OCR runs through the orchestrator
  with `FakeOCRProvider`; recognized text flows into translation.
- `tests/integration/test_pipeline_fallback.py::test_ocr_unavailable_fails_job_with_clear_error`:
  an unavailable OCR engine fails the job with a `PipelineError` naming the cause.
- `tests/unit/test_ocr_providers.py`: punctuation canonicalization and
  provider output.
- `tests/unit/test_compute_and_registry.py`: the default registry exposes
  only `manga_ocr` for OCR.
- `tests/unit/test_config_and_keyring.py`: legacy OCR config migration.

## Status

MangaOCR is wired and verified on `samples/ja/` (real text recognized, using
CUDA when available). PaddleOCR, EasyOCR and MIT-48px were removed with the
Japanese-only rescope (2026-12-09).

Our own OCR model is being prepared (D13): `docs/features/ocr-training-data.md`.

Earlier custom OCR training (Track B) is no longer part of this project; its
history was kept outside the repo in
`../image-translator-archive/docs/features/ocr-with-track-b-history.md` (archive deleted 2026-12-09).
