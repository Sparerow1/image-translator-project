"""Default registrations for the model registry (upstream pre-trained models).

Every model, including any future replacement, registers through the same
:class:`ModelRegistry` API, so swapping a model is a registry entry, not a
pipeline change (``python-backend``). The app is Japanese-manga-only, so
entries are not filtered by language.
"""

from __future__ import annotations

from collections.abc import Callable

from ..models.enums import Stage
from ..providers.detection import CTDDetector, DetV4Detector, OpenCVDetector
from ..providers.ocr import InksightOCRProvider, MangaOCRProvider
from ..providers.restoration import LaMaMangaRestorer, OpenCVInpaintRestorer
from .registry import ModelRegistry

# Weightless, offline fallbacks used when a selected model's weights/deps are
# unavailable (so the app still produces output instead of erroring).
FALLBACK_DETECTOR = "opencv"
FALLBACK_RESTORER = "opencv_inpaint"
# Used when our own OCR model can't run: its weights are not published.
FALLBACK_OCR = "manga_ocr"


def detector_fallbacks(model_id: str) -> tuple[str, ...]:
    """Detectors to try, in order, when ``model_id`` can't run."""
    if model_id == FALLBACK_DETECTOR:
        return ()
    if model_id == DetV4Detector.model_id:
        return (CTDDetector.model_id, FALLBACK_DETECTOR)
    return (FALLBACK_DETECTOR,)


def ocr_fallbacks(model_id: str) -> tuple[str, ...]:
    """OCR engines to try, in order, when ``model_id`` can't run."""
    return (FALLBACK_OCR,) if model_id == "inksight_ocr" else ()


def build_default_registry(*, allow_downloads: Callable[[], bool] = lambda: True
                           ) -> ModelRegistry:
    """Return a registry with the upstream models (``PLAN.md``) and our own.

    Args:
        allow_downloads: Called each time a model that needs downloaded
            weights (CTD, big-LaMa) is created, so a Settings change applies to the next job
            without rebuilding the registry.
    """
    registry = ModelRegistry()

    # --- Detection ---
    registry.register(Stage.DETECTION, "ctd",
                      lambda c: CTDDetector(device=c.torch_device,
                                            allow_download=allow_downloads()),
                      label="CTD")
    registry.register(Stage.DETECTION, "det_v4",
                      lambda c: DetV4Detector(device=c.torch_device),
                      label="Inksight 4", installed=DetV4Detector.is_installed)
    registry.register(Stage.DETECTION, "opencv",
                      lambda c: OpenCVDetector(device=c.torch_device),
                      label="Basic")

    # --- OCR ---
    registry.register(Stage.OCR, "inksight_ocr",
                      lambda c: InksightOCRProvider(device=c.torch_device),
                      label="Inksight OCR", installed=InksightOCRProvider.is_installed)
    registry.register(Stage.OCR, "manga_ocr",
                      lambda c: MangaOCRProvider(device=c.torch_device),
                      label="MangaOCR")

    # --- Restoration ---
    registry.register(Stage.RESTORATION, "lama_manga",
                      lambda c: LaMaMangaRestorer(device=c.torch_device,
                                                  allow_download=allow_downloads()),
                      label="big-LaMa (manga)")
    registry.register(Stage.RESTORATION, "opencv_inpaint",
                      lambda c: OpenCVInpaintRestorer(),
                      label="OpenCV inpaint (no weights)")

    return registry
