"""Default registrations for the model registry (upstream pre-trained models).

Every model, including any future replacement, registers through the same
:class:`ModelRegistry` API, so swapping a model is a registry entry, not a
pipeline change (``python-backend``). The app is Japanese-manga-only, so
entries are not filtered by language.
"""

from __future__ import annotations

from collections.abc import Callable

from ..models.enums import Stage
from ..providers.detection import CTDDetector, OpenCVDetector
from ..providers.ocr import MangaOCRProvider
from ..providers.restoration import (
    AOTRestorer,
    LaMaMPERestorer,
    LaMaRestorer,
    OpenCVInpaintRestorer,
)
from .registry import ModelRegistry

# Weightless, offline fallbacks used when a selected model's weights/deps are
# unavailable (so the app still produces output instead of erroring).
FALLBACK_DETECTOR = "opencv"
FALLBACK_RESTORER = "opencv_inpaint"


def build_default_registry(*, allow_downloads: Callable[[], bool] = lambda: True
                           ) -> ModelRegistry:
    """Return a registry populated with the upstream models (``PLAN.md``).

    Args:
        allow_downloads: Called each time a model that needs downloaded
            weights is created, so a Settings change applies to the next job
            without rebuilding the registry.
    """
    registry = ModelRegistry()

    # --- Detection ---
    registry.register(Stage.DETECTION, "ctd",
                      lambda c: CTDDetector(device=c.torch_device,
                                            allow_download=allow_downloads()),
                      label="CTD")
    registry.register(Stage.DETECTION, "opencv",
                      lambda c: OpenCVDetector(device=c.torch_device),
                      label="OpenCV (no weights)")

    # --- OCR ---
    registry.register(Stage.OCR, "manga_ocr",
                      lambda c: MangaOCRProvider(device=c.torch_device),
                      label="MangaOCR")

    # --- Restoration ---
    registry.register(Stage.RESTORATION, "lama_mpe",
                      lambda c: LaMaMPERestorer(device=c.torch_device),
                      label="LaMa MPE")
    registry.register(Stage.RESTORATION, "aot",
                      lambda c: AOTRestorer(device=c.torch_device), label="AOT")
    registry.register(Stage.RESTORATION, "lama_large",
                      lambda c: LaMaRestorer(device=c.torch_device),
                      label="LaMa big-lama")
    registry.register(Stage.RESTORATION, "opencv_inpaint",
                      lambda c: OpenCVInpaintRestorer(),
                      label="OpenCV inpaint (no weights)")

    return registry
