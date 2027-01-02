# `image_translator/registry/`

## Overview

The `ModelRegistry` (`PLAN.md` "Key abstractions") maps `(Stage, model_id)`
to a lazy factory with availability filtering. The orchestrator and UI go
through it — never concrete provider classes or static lists.

## `registry.py`

### `ModelEntry`
- Frozen metadata + factory: `stage`, `model_id`, `factory`, `gpu_only`,
  `label` (shown in Settings for detectors), `installed` (optional check).

### `ModelRegistry`
- `register(stage, model_id, factory, *, gpu_only=False, label="", installed=None)`
  — duplicate keys raise `RegistryError`.
- `entry(stage, model_id) -> ModelEntry` — unknown raises `RegistryError`.
- `available(stage, compute) -> list[str]` — sorted ids for `stage`, with
  GPU-only models hidden on CPU and models whose `installed()` is False hidden
  (`create` still works). No language filter (Japanese-only app).
- `create(stage, model_id, compute)` — instantiate via factory; GPU-only on
  CPU raises `RegistryError`. Weights load lazily inside the provider.

## `builtin.py`

- `build_default_registry(*, allow_downloads: Callable[[], bool] = lambda: True)
  -> ModelRegistry` — upstream models: detection
  (`ctd`, our own `det_v4` "Inksight 4" when its weights are installed, and the
  weightless `opencv` "Basic"), OCR (our own
  `inksight_ocr` when its weights are installed, and `manga_ocr`), restoration
  (`lama_manga` big-LaMa + weightless `opencv_inpaint`; `lama_mpe`/`aot`/
  `lama_large` were removed 2026-12-14, D5).
  `allow_downloads` is called on every `create` of `ctd` and `lama_manga`
  and passed as `allow_download=...`, so a Settings change applies to the
  next job without rebuilding the registry.
- `detector_fallbacks(model_id) -> tuple[str, ...]` — detectors to try in order:
  `det_v4` → `ctd`, `opencv`; `opencv` → none; anything else → `opencv`.
- `ocr_fallbacks(model_id) -> tuple[str, ...]` — `inksight_ocr` → `manga_ocr`; else none.
- Fallback ids: `FALLBACK_DETECTOR="opencv"`, `FALLBACK_OCR="manga_ocr"`,
  `FALLBACK_RESTORER="opencv_inpaint"` — used by the orchestrator's graceful
  fallback.
