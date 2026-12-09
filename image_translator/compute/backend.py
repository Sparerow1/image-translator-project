"""Compute backends with automatic CPU fallback.

``CPUBackend`` is always available. ``CUDABackend`` / ``ROCmBackend`` probe the
hardware lazily — ``torch`` is imported *inside* the availability check so a
machine without it (or without a GPU) still runs CPU-only (``python-backend``
"don't import torch at module load time").
"""

from __future__ import annotations

import logging
import warnings
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


def _cuda_is_available() -> bool:
    """Probe ``torch.cuda.is_available()`` quietly.

    Torch emits a noisy ``UserWarning`` (and may raise) when a GPU is present
    but the driver is too old / unusable. We suppress that and treat any such
    condition as "no usable GPU" so the app falls back to CPU silently rather
    than printing a scary warning at every launch.
    """
    try:
        import torch
    except ImportError:
        return False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return bool(torch.cuda.is_available())
    except Exception:  # driver/runtime issues -> treat as unavailable
        logger.debug("torch.cuda.is_available() raised", exc_info=True)
        return False


@runtime_checkable
class ComputeBackend(Protocol):
    """Where models run; chosen by the registry, with CPU fallback."""

    name: str
    torch_device: str

    def is_available(self) -> bool:
        """Whether this backend can actually run on the current machine."""
        ...

    def to_device(self, model: Any) -> Any:
        """Move ``model`` onto this backend's device (no-op for CPU)."""
        ...


class CPUBackend:
    """Always-available CPU backend."""

    name = "cpu"
    torch_device = "cpu"

    def is_available(self) -> bool:
        return True

    def to_device(self, model: Any) -> Any:
        return model


class _TorchGPUBackend:
    """Shared base for CUDA/ROCm backends that defer ``torch`` import."""

    name = "gpu"
    torch_device = "cuda"

    def is_available(self) -> bool:
        return _cuda_is_available()

    def to_device(self, model: Any) -> Any:
        if hasattr(model, "to"):
            return model.to(self.torch_device)
        return model


class CUDABackend(_TorchGPUBackend):
    """NVIDIA CUDA backend."""

    name = "cuda"
    torch_device = "cuda"

    def is_available(self) -> bool:
        if not super().is_available():
            return False
        try:
            import torch

            return getattr(torch.version, "hip", None) is None
        except ImportError:  # pragma: no cover
            return False


class ROCmBackend(_TorchGPUBackend):
    """AMD ROCm backend (Linux). Reports available only on a HIP torch build."""

    name = "rocm"
    torch_device = "cuda"  # ROCm torch exposes the CUDA device API

    def is_available(self) -> bool:
        try:
            import torch
        except ImportError:
            return False
        if getattr(torch.version, "hip", None) is None:
            return False
        return _cuda_is_available()


def detect_backend(*, prefer_gpu: bool = True) -> ComputeBackend:
    """Return the best available backend, falling back to CPU.

    Args:
        prefer_gpu: When ``True``, try CUDA then ROCm before CPU. When
            ``False``, always return :class:`CPUBackend`.
    """
    if prefer_gpu:
        for backend in (CUDABackend(), ROCmBackend()):
            if backend.is_available():
                logger.info("Selected %s compute backend", backend.name)
                return backend
    logger.info("Using CPU compute backend")
    return CPUBackend()


def available_backends() -> list[ComputeBackend]:
    """Return all backends that are currently usable (CPU always included)."""
    backends: list[ComputeBackend] = [CPUBackend()]
    for backend in (CUDABackend(), ROCmBackend()):
        if backend.is_available():
            backends.append(backend)
    return backends
