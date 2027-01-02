# Model registry, compute backends, settings & keys

## What it does

- **Model registry** — maps each pipeline stage to user-selectable model ids
  with availability filtering, so Settings dropdowns reflect what actually
  runs on the current hardware (`PLAN.md` "Model registry", "Model manager
  UX"). All models are upstream pre-trained; there is no language filter
  (the app is Japanese-only).
- **Compute backends** — CPU always available; CUDA/ROCm probed lazily with
  automatic CPU fallback (`PLAN.md` "Compute").
- **Settings & keys** — persisted preferences (not secrets); API keys in the
  OS keyring only.

## How it's implemented

- `image_translator/registry/registry.py` — `ModelRegistry`
  (`register`, `available`, `create`, `entry`); GPU-only models hidden on CPU,
  and models with an `installed` check hidden until it passes (`det_v4`, `inksight_ocr`).
- `image_translator/registry/builtin.py` — `build_default_registry()` with
  the defaults (detector `ctd`; OCR `inksight_ocr`, falling back to `manga_ocr`; restorer `lama_manga`)
  plus our own `det_v4` ("Inksight 4") and the weightless `opencv` ("Basic") /
  `opencv_inpaint` alternates and the `FALLBACK_DETECTOR`/`FALLBACK_RESTORER`
  ids used for graceful fallback (`docs/features/offline-fallback.md`).
- `image_translator/compute/backend.py` — `CPUBackend`, `CUDABackend`,
  `ROCmBackend`, `detect_backend()`, `available_backends()`. `torch` is
  imported inside the probes only; `_cuda_is_available()` suppresses the noisy
  CUDA driver warning and falls back to CPU quietly.
- `image_translator/config.py` — `AppConfig`, `ModelSelection`,
  `ProviderSettings`, paths (`models_cache_dir`, `workspaces_dir`).
- `image_translator/keyring_store.py` — `set/get/has/delete_api_key`.

See `docs/reference/image_translator/registry.md`,
`docs/reference/image_translator/compute.md`,
`docs/reference/image_translator/config.md`.

## Configuration

- Weights cache: `~/.cache/image-translator/models/`.
- Defaults in `ModelSelection`; edited via the Settings dialog.

## Testing

- `tests/unit/test_compute_and_registry.py` — CPU always available;
  `detect_backend` CPU fallback without a GPU; GPU-only hidden on CPU and
  `create` raises on CPU; OCR filtered by language; default ids match
  `PLAN.md`; entries are `UPSTREAM` track.
- `tests/unit/test_config_and_keyring.py` — config defaults match `PLAN.md`,
  save/load roundtrip, missing-file defaults, keyring set/get/delete, no
  secret fields serialized.

## Status

Complete & tested.
