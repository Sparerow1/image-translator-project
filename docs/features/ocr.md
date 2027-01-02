# OCR

## What it does

Recognizes the Japanese text in each cropped region. Two engines, chosen in Settings → **OCR**:

| | Inksight OCR (ours, default) | MangaOCR |
|---|---|---|
| Character errors, 200 test pages | **1.96 %** | 3.59 % |
| Character errors, hard text | **11.3 %** | 26.6 % |
| Time per block on a CPU (79 blocks, 5 sample pages) | **0.11 s** | 0.43 s |
| Weights | not published; in the release package, or put in the model cache by hand | downloads itself |

Our numbers are those of the exported file on the CPU. On the GPU during scoring it was
1.99 % and 11.4 % (half-precision numbers; 22 of 1,877 readings differ).

If Inksight OCR can't run (weights missing or damaged, no `onnxruntime`), the job uses
MangaOCR and shows "Inksight OCR unavailable — using MangaOCR." If that is missing too, the
job fails with `PipelineError("OCR unavailable: …")`.

## How it's implemented

- `image_translator/providers/ocr.py`: `InksightOCRProvider` (`inksight_ocr`, ONNX Runtime,
  CPU only), `MangaOCRProvider` (`manga_ocr`, uses the GPU if there is one),
  `FakeOCRProvider` for tests. Both real ones read vertical text natively, so crops are not
  rotated. `canonicalize_ocr_punctuation` cleans up every engine's punctuation.
- `image_translator/providers/ocr_net.py`: block preparation and characters, shared with
  training, so the app and the training see a block the same way.
- `training/ocr/model/onnx_export.py` makes the weights file: one file with the network, the
  loop that writes the text, and the character list. It is compared with PyTorch.
- `PipelineOrchestrator._run_ocr` tries the fallback (`ocr_fallbacks` in `registry/builtin.py`).

**Uncertain readings are flagged for review (2027-01-02):** below 90 % confidence
(`UNSURE_OCR` in `pipeline/orchestrator.py`) a text gets ⚠ and the reason in the review editor.

| Blocks | Flagged | Of those, really wrong |
|---|---|---|
| 200 test pages | 4.5 % | 79 % |
| Validation | 3.1 % | 74 % |
| Hard text | 35.1 % | 85 % |

On the test pages this catches 33 % of all wrong readings and 63 % of the badly wrong ones, so
a text without a flag can still be wrong. MangaOCR always reports 1.0: its readings are never
flagged. Sound effects are flagged only when they are translated.

See `docs/reference/image_translator/providers.md`. How the model was trained:
`docs/features/ocr-model-training.md`.

## Configuration

- `AppConfig.models.ocr` (default `inksight_ocr`). Settings lists Inksight OCR only when its
  weights are installed; saving other settings without them keeps the default.
- Weights: `~/.cache/image-translator/models/ocr/inksight-ocr-1.onnx`, or the release package.
- **Older settings files:** a saved `manga_ocr` becomes `inksight_ocr` once, as it was the only
  choice then. Files saved since have a `version` and keep their choice. `ocr_manga` still maps
  to `ocr`, and removed engines reset to the default.
- Install: the `ocr` and `ocr-manga` extras (both in `app-all`).

## Testing

- `tests/unit/test_ocr_providers.py`: crop preparation, confidence, missing or damaged weights,
  no ONNX Runtime, punctuation.
- `tests/unit/test_training_ocr_model.py`: a small trained network is exported and read through
  the app's provider; longest text; a file that differs is refused; the `export` command.
- `tests/integration/test_pipeline_fallback.py`: fallback to MangaOCR, reused on later pages;
  both missing.
- `tests/integration/test_inksight_ocr_real.py`: the real weights in the pipeline (skipped
  without them).
- `tests/unit/test_config_and_keyring.py`, `tests/e2e/test_app_flow.py`: settings.

## Status

In the app since 2027-01-01, QA-passed. It can't write a few rare characters (`〇`, 螢) and is
still weak on messy handwriting.
