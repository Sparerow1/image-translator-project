# `image_translator/registry/`

## Overview

The `ModelRegistry` (`PLAN.md` "Key abstractions") maps `(Stage, model_id)`
to a lazy factory with availability filtering. The orchestrator and UI go
through it — never concrete provider classes or static lists.

## `registry.py`

### `ModelEntry`
- Frozen metadata + factory: `stage`, `model_id`, `factory`, `gpu_only`,
  `label`.

### `ModelRegistry`
- `register(stage, model_id, factory, *, gpu_only=False, label="")`
  — duplicate keys raise `RegistryError`.
- `entry(stage, model_id) -> ModelEntry` — unknown raises `RegistryError`.
- `available(stage, compute) -> list[str]` — sorted ids for `stage`, with
  GPU-only models hidden on CPU. No language filter (Japanese-only app).
- `create(stage, model_id, compute)` — instantiate via factory; GPU-only on
  CPU raises `RegistryError`. Weights load lazily inside the provider.

## `builtin.py`

- `build_default_registry(*, allow_downloads: Callable[[], bool] = lambda: True)
  -> ModelRegistry` — upstream models: detection
  (`ctd` + weightless `opencv`), OCR (`manga_ocr`), restoration
  (`lama_manga` big-LaMa + weightless `opencv_inpaint`; `lama_mpe`/`aot`/
  `lama_large` were removed 2026-12-14, D5).
  `allow_downloads` is called on every `create` of `ctd` and `lama_manga`
  and passed as `allow_download=...`, so a Settings change applies to the
  next job without rebuilding the registry.
- Fallback ids: `FALLBACK_DETECTOR="opencv"`,
  `FALLBACK_RESTORER="opencv_inpaint"` — used by the orchestrator's graceful
  fallback. There is no OCR fallback.
