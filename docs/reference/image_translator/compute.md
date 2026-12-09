# `image_translator/compute/`

## Overview

Implements the `ComputeBackend` abstraction (`PLAN.md` "Key abstractions")
with automatic CPU fallback. `torch` is imported only inside availability
probes so CPU-only machines (and this offline env) work without it.

## `backend.py`

### `_cuda_is_available() -> bool`
- Probes `torch.cuda.is_available()` inside `warnings.catch_warnings()` with
  warnings silenced and exceptions broad-caught, so a present-but-unusable GPU
  (e.g. driver too old) yields a quiet CPU fallback instead of a noisy torch
  `UserWarning` at every launch. Used by `CUDABackend`/`ROCmBackend`.

### `ComputeBackend` (Protocol)
- Attributes: `name`, `torch_device`. Methods: `is_available()`,
  `to_device(model)`.

### `CPUBackend`
- `name="cpu"`. Always available; `to_device` is a no-op.

### `CUDABackend` / `ROCmBackend`
- Probe `torch.cuda.is_available()` inside `is_available()`; CUDA requires a
  non-HIP torch build, ROCm requires a HIP build. `to_device` moves a model
  with `.to(device)`.

### Functions
- `detect_backend(prefer_gpu=True) -> ComputeBackend` — best available
  backend, falling back to CPU. With `prefer_gpu=False` always CPU.
- `available_backends() -> list[ComputeBackend]` — CPU plus any usable GPU
  backend (drives Settings).
