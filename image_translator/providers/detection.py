"""Text-detection providers (upstream CTD, a weightless OpenCV detector, a fake).

CTD lazy-loads its weights on the first ``detect`` call and raises
:class:`ProviderUnavailableError` if the backing library or downloaded weights
are missing — the app stays importable and fast
without them (``python-backend`` "lazy load in create()/first use").
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from ..config import models_cache_dir
from ..errors import ModelLoadError, ProviderUnavailableError
from ..models.enums import Orientation, RegionKind
from ..models.geometry import BBox
from ..models.regions import TextRegion

if TYPE_CHECKING:
    from PIL.Image import Image

logger = logging.getLogger(__name__)


class _LazyWeightDetector:
    """Base for upstream detectors that download/load weights on first use."""

    model_id = "abstract"
    weight_filename = ""

    def __init__(self, *, device: str = "cpu", confidence_threshold: float = 0.4,
                 box_threshold: float = 0.7) -> None:
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.box_threshold = box_threshold
        self._model = None

    def _weights_path(self) -> Path:
        return models_cache_dir() / "detection" / self.weight_filename

    def _load(self):  # noqa: ANN202 - returns backend-specific model object
        raise NotImplementedError

    def _ensure_loaded(self) -> None:
        if self._model is None:
            self._model = self._load()

    def detect(self, image: Image) -> list[TextRegion]:  # noqa: ARG002
        self._ensure_loaded()
        raise ProviderUnavailableError(
            f"{self.model_id}: inference not wired in this build — install the "
            "'detect' extra and provide weights, or use a fake in tests."
        )


class CTDDetector(_LazyWeightDetector):
    """Comic Text Detector (default detector).

    Weights: ``comictextdetector.pt`` from the manga-image-translator releases.
    """

    model_id = "ctd"
    weight_filename = "comictextdetector.pt"

    def __init__(self, *, device: str = "cpu", confidence_threshold: float = 0.4,
                 box_threshold: float = 0.7, unclip_ratio: float = 2.3,
                 merge_horizontal_lines: bool = False) -> None:
        super().__init__(device=device, confidence_threshold=confidence_threshold,
                         box_threshold=box_threshold)
        self.unclip_ratio = unclip_ratio
        self.merge_horizontal_lines = merge_horizontal_lines

    def _load(self):
        path = self._weights_path()
        if not path.exists():
            raise ModelLoadError(
                f"CTD weights not found at {path}. They download on first run; "
                "in this environment provide them manually or use a fake."
            )
        try:  # pragma: no cover - requires torch + weights
            import torch

            return torch.jit.load(str(path), map_location=self.device)
        except ImportError as exc:
            raise ProviderUnavailableError(
                "CTD requires torch. Install 'image-translator[detect]'."
            ) from exc


class OpenCVDetector:
    """Weightless speech-bubble text detector (classic OpenCV).

    Needs **no model weights and no network**, so the app produces real region
    boxes fully offline. Manga dialogue lives in speech bubbles — white
    regions enclosed by a dark outline. Pipeline: Otsu threshold → flood-fill
    the page background inward from the borders → the white regions that remain
    are bubble interiors (enclosed by outlines) → keep those whose size, dark
    (ink) fraction, and solidity look like a text bubble. Orientation is
    inferred from the box aspect ratio (taller-than-wide → vertical).

    Lower fidelity than CTD on open/borderless text and SFX, but it reliably
    finds the dialogue bubbles that carry most of the translation.
    """

    model_id = "opencv"

    def __init__(self, *, device: str = "cpu", min_area_ratio: float = 0.003,
                 max_area_ratio: float = 0.4, min_dark_frac: float = 0.03,
                 max_dark_frac: float = 0.6, min_solidity: float = 0.35,
                 min_side_px: int = 24, dark_threshold: int = 110) -> None:
        self.device = device  # unused (CPU only) but kept for factory uniformity
        self.min_area_ratio = min_area_ratio
        self.max_area_ratio = max_area_ratio
        self.min_dark_frac = min_dark_frac
        self.max_dark_frac = max_dark_frac
        self.min_solidity = min_solidity
        self.min_side_px = min_side_px
        self.dark_threshold = dark_threshold

    def detect(self, image: Image) -> list[TextRegion]:
        import cv2
        import numpy as np

        gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
        h, w = gray.shape
        page_area = float(h * w)

        # Text/outlines -> 0, everything else (bubbles + page background) -> 255.
        _, binary = cv2.threshold(gray, 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # Flood-fill the white page background inward from the borders, so only
        # white regions *enclosed* by an outline (bubble interiors) stay 255.
        filled = binary.copy()
        ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        seeds = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1),
                 (w // 2, 0), (w // 2, h - 1), (0, h // 2), (w - 1, h // 2)]
        for sx, sy in seeds:
            if filled[sy, sx] == 255:
                cv2.floodFill(filled, ff_mask, (sx, sy), 0)

        contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        boxes: list[BBox] = []
        for contour in contours:
            x, y, bw, bh = cv2.boundingRect(contour)
            area = float(bw * bh)
            if area < self.min_area_ratio * page_area:
                continue
            if area > self.max_area_ratio * page_area:
                continue
            if bw < self.min_side_px or bh < self.min_side_px:
                continue
            sub = gray[y:y + bh, x:x + bw]
            dark_frac = float((sub < self.dark_threshold).mean())
            if not self.min_dark_frac <= dark_frac <= self.max_dark_frac:
                continue  # too empty (no text) or too dense (line art)
            if cv2.contourArea(contour) / area < self.min_solidity:
                continue  # bubble interiors are fairly solid blobs
            boxes.append(BBox(float(x), float(y), float(bw), float(bh)))

        # Reading order: manga reads top-to-bottom, right-to-left.
        band = max(1.0, h * 0.12)
        boxes.sort(key=lambda b: (round(b.y / band), -b.x))
        regions: list[TextRegion] = []
        for i, box in enumerate(boxes):
            orientation = (Orientation.VERTICAL if box.height > 1.3 * box.width
                           else Orientation.HORIZONTAL)
            regions.append(TextRegion(id=i, bbox=box, orientation=orientation,
                                      kind=RegionKind.DIALOGUE, confidence=0.5))
        return regions


class FakeDetector:
    """Deterministic detector for tests and offline pipeline runs.

    Splits the image into evenly spaced horizontal bands as fake "bubbles".
    Optionally attaches furigana sub-regions to exercise the strip path.
    """

    model_id = "fake_detector"

    def __init__(self, *, region_count: int = 2, orientation: Orientation =
                 Orientation.HORIZONTAL, with_furigana: bool = False) -> None:
        self.region_count = region_count
        self.orientation = orientation
        self.with_furigana = with_furigana

    def detect(self, image: Image) -> list[TextRegion]:
        width, height = image.size
        band = height / max(1, self.region_count)
        regions: list[TextRegion] = []
        for i in range(self.region_count):
            bbox = BBox(x=width * 0.1, y=band * i + band * 0.1,
                        width=width * 0.8, height=band * 0.8)
            furigana: tuple[BBox, ...] = ()
            if self.with_furigana and self.orientation is Orientation.VERTICAL:
                furigana = (BBox(x=bbox.x2 - 6, y=bbox.y, width=5, height=bbox.height),)
            regions.append(
                TextRegion(id=i, bbox=bbox, orientation=self.orientation,
                           kind=RegionKind.DIALOGUE, confidence=0.9,
                           furigana_regions=furigana)
            )
        return regions
