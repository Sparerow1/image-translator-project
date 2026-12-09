"""Compute backend selection (CPU / CUDA / ROCm) with CPU fallback."""

from __future__ import annotations

from .backend import (
    ComputeBackend,
    CPUBackend,
    CUDABackend,
    ROCmBackend,
    available_backends,
    detect_backend,
)

__all__ = [
    "CPUBackend",
    "CUDABackend",
    "ComputeBackend",
    "ROCmBackend",
    "available_backends",
    "detect_backend",
]
