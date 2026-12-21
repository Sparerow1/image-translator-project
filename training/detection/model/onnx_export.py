"""Export a trained detector to ONNX and check it in OpenCV's ``cv2.dnn`` (D10).

The app loads models through ``cv2.dnn`` (no PyTorch at runtime), so the
export is only accepted if ``cv2.dnn`` gives the same outputs as PyTorch.
The graph is exported at one example size (``cv2.dnn`` can't read
symbolic sizes), but as the network is fully convolutional, ``cv2.dnn``
runs it at any height and width that are multiples of 32;
:func:`check_onnx` checks several sizes.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import cv2
import numpy as np
import torch

from .network import ExportWrapper, TextDetector, output_names

OPSET = 17


class OnnxCheckError(RuntimeError):
    """``cv2.dnn`` could not load the model or gave different outputs."""


def export_onnx(model: TextDetector, path: Path, *, height: int = 1024,
                width: int = 736) -> Path:
    """Write ``model`` as ONNX to ``path`` (traced at ``height`` x ``width``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = ExportWrapper(model.cpu()).eval()
    example = torch.rand(1, 1, height, width)
    # The TorchScript exporter is deprecated, but its plain graphs load in
    # cv2.dnn and it needs no onnxscript; the check below guards the result.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(wrapper, (example,), str(path), opset_version=OPSET,
                          input_names=["gray"], output_names=output_names(),
                          dynamo=False)
    model.eval()  # the exporter restores the wrapper's mode, which can flip children
    return path


def run_cv2(path: Path, image: np.ndarray) -> list[np.ndarray]:
    """Run the ONNX model in ``cv2.dnn`` on one ``(H, W)`` float32 0..1 page."""
    net = cv2.dnn.readNetFromONNX(str(path))
    net.setInput(image[None, None].astype(np.float32), "gray")
    return list(net.forward(output_names()))


def check_onnx(model: TextDetector, path: Path, sizes: tuple[tuple[int, int], ...] = (
               (1024, 736), (736, 1024)), atol: float = 1e-3) -> float:
    """Compare ``cv2.dnn`` with PyTorch on random pages of each size.

    Returns:
        The largest absolute difference seen.

    Raises:
        OnnxCheckError: if loading fails or a difference exceeds ``atol``.
    """
    wrapper = ExportWrapper(model.cpu()).eval()
    worst = 0.0
    rng = np.random.default_rng(0)
    for height, width in sizes:
        image = rng.random((height, width), dtype=np.float32)
        try:
            got = run_cv2(path, image)
        except cv2.error as exc:
            raise OnnxCheckError(f"cv2.dnn failed on {height}x{width}: {exc}") from exc
        with torch.no_grad():
            want = [t.numpy() for t in wrapper(torch.from_numpy(image)[None, None])]
        for name, a, b in zip(output_names(), got, want, strict=True):
            if a.shape != b.shape:
                raise OnnxCheckError(f"{name}: cv2 shape {a.shape} != torch {b.shape}")
            diff = float(np.abs(a - b).max())
            # Distances are in pixels; compare them relative to their size.
            limit = atol * max(1.0, float(np.abs(b).max())) if name.startswith("distance") \
                else atol
            if diff > limit:
                raise OnnxCheckError(f"{name} differs by {diff:.5f} at {height}x{width}")
            worst = max(worst, diff)
    return worst
