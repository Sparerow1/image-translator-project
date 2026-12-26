"""Text-detection providers: CTD, our det-v4, a weightless OpenCV detector, a fake.

CTD downloads and loads its weights on the first ``detect`` call and raises
:class:`ModelLoadError` if they are unavailable, so the app stays importable
and fast without them (``python-backend`` "lazy load in create()/first use").
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..errors import ModelLoadError
from ..models.enums import Orientation, RegionKind
from ..models.geometry import BBox
from ..models.regions import MIN_MASK_PIXELS, TextRegion
from .weights import CTD_ONNX, DET_V4_ONNX, Opener, ensure_weights, is_cached

if TYPE_CHECKING:
    from PIL.Image import Image

logger = logging.getLogger(__name__)


def orientation_from_box(box: BBox) -> Orientation:
    """Infer text direction from box shape: taller than wide -> vertical."""
    return Orientation.VERTICAL if box.height > 1.3 * box.width else Orientation.HORIZONTAL


def sort_reading_order(boxes: list[BBox], page_height: float) -> list[BBox]:
    """Sort boxes in manga reading order: top-to-bottom bands, right-to-left.

    Boxes whose tops fall in the same horizontal band (12% of the page height)
    are read right to left.
    """
    band = max(1.0, page_height * 0.12)
    return sorted(boxes, key=lambda b: (round(b.y / band), -b.x))


def letterbox(rgb: np.ndarray, size: int) -> tuple[np.ndarray, float]:
    """Resize ``rgb`` so its long side is ``size`` and pad bottom/right to a square.

    Returns:
        ``(canvas, scale)`` where ``canvas`` is ``size x size x 3`` uint8 and
        ``scale`` maps original pixels to canvas pixels.
    """
    import cv2

    h, w = rgb.shape[:2]
    scale = size / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=interp)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[:new_h, :new_w] = resized
    return canvas, scale


def decode_ctd_blocks(blk: np.ndarray, *, scale: float, image_size: tuple[int, int],
                      confidence_threshold: float, nms_threshold: float,
                      min_side_px: float = 4.0,
                      containment_threshold: float = 0.8) -> list[tuple[BBox, float]]:
    """Turn CTD's ``blk`` output into text-block boxes in original-image pixels.

    Written from the tensor layout measured in the 2026-12-11 spike, not from
    upstream code (``docs/DECISIONS.md`` D3 rule 1): ``blk`` is
    ``[1, N, 7]`` rows of ``cx, cy, w, h, objectness, cls0, cls1`` in
    letterboxed-input pixels, already probabilities. Score is
    ``objectness * max(cls)``; overlapping boxes are reduced with NMS, then a
    box lying mostly inside a higher-scored box is dropped too (NMS keeps such
    nested pairs because their IoU is low, and OCR would read the text twice).

    Args:
        blk: The raw ``blk`` output array.
        scale: Letterbox scale (input pixels per original pixel).
        image_size: Original ``(width, height)``, used to clip boxes.
        confidence_threshold: Minimum score to keep a block.
        nms_threshold: IoU above which the lower-scored box is dropped.
        min_side_px: Drop boxes thinner than this (original pixels).
        containment_threshold: Drop a box when at least this fraction of its
            area lies inside an already-kept, higher-scored box.

    Returns:
        ``(bbox, score)`` pairs, highest score first.
    """
    import cv2

    rows = np.asarray(blk, dtype=np.float32).reshape(-1, 7)
    scores = rows[:, 4] * rows[:, 5:].max(axis=1)
    keep = scores >= confidence_threshold
    rows, scores = rows[keep], scores[keep]
    if rows.size == 0:
        return []
    cx, cy, bw, bh = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
    xywh = np.stack([cx - bw / 2, cy - bh / 2, bw, bh], axis=1)
    picked = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(),
                              confidence_threshold, nms_threshold)
    width, height = image_size
    results: list[tuple[BBox, float]] = []
    for i in np.asarray(picked, dtype=int).reshape(-1):
        x, y, w, h = (xywh[i] / scale).tolist()
        x1, y1 = max(0.0, x), max(0.0, y)
        x2, y2 = min(float(width), x + w), min(float(height), y + h)
        if x2 - x1 < min_side_px or y2 - y1 < min_side_px:
            continue
        results.append((BBox(x1, y1, x2 - x1, y2 - y1), float(scores[i])))
    results.sort(key=lambda item: item[1], reverse=True)
    kept: list[tuple[BBox, float]] = []
    for box, score in results:
        if any(_overlap_fraction(box, other) >= containment_threshold
               for other, _ in kept):
            continue
        kept.append((box, score))
    return kept


def seg_to_page_mask(seg: np.ndarray, *, scale: float, image_size: tuple[int, int],
                     threshold: float) -> np.ndarray:
    """Turn CTD's ``seg`` output into a binary text mask in page pixels.

    ``seg`` is ``[1, 1, S, S]`` per-pixel text probability over the
    letterboxed input (spike, 2026-12-11). The padding is cut off, the rest is
    resized back to the page, and pixels above ``threshold`` become 255.

    Args:
        seg: The raw ``seg`` output array.
        scale: Letterbox scale (input pixels per original pixel).
        image_size: Original ``(width, height)``.
        threshold: Probability above which a pixel counts as text ink.

    Returns:
        ``uint8`` array of shape ``(height, width)``: 255 = text, 0 = not.
    """
    import cv2

    width, height = image_size
    prob = np.asarray(seg, dtype=np.float32).reshape(seg.shape[-2], seg.shape[-1])
    used_w = min(prob.shape[1], max(1, round(width * scale)))
    used_h = min(prob.shape[0], max(1, round(height * scale)))
    page = cv2.resize(prob[:used_h, :used_w], (width, height),
                      interpolation=cv2.INTER_LINEAR)
    return np.where(page > threshold, 255, 0).astype(np.uint8)


def _overlap_fraction(inner: BBox, outer: BBox) -> float:
    """Fraction of ``inner``'s area that lies inside ``outer``."""
    w = min(inner.x2, outer.x2) - max(inner.x, outer.x)
    h = min(inner.y2, outer.y2) - max(inner.y, outer.y)
    if w <= 0 or h <= 0 or inner.area <= 0:
        return 0.0
    return (w * h) / inner.area


def _read_net(path: Path, name: str):  # noqa: ANN202 - returns cv2.dnn.Net
    """Load an ONNX file into ``cv2.dnn`` on CPU, or raise :class:`ModelLoadError`."""
    import cv2

    try:
        net = cv2.dnn.readNetFromONNX(str(path))
    except cv2.error as exc:
        raise ModelLoadError(f"Could not load {name} weights from {path}: {exc}") from exc
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return net


class CTDDetector:
    """Comic Text Detector (default detector), run through OpenCV's ``cv2.dnn``.

    Uses CTD's ONNX export with our own post-processing, so no GPL code and no
    torch are needed (``docs/DECISIONS.md`` D3). The weights (~95 MB) download
    on first use into ``~/.cache/image-translator/models/detection/`` and are
    SHA-256-checked (:mod:`.weights`). If they are unavailable (downloads off,
    no network, bad checksum) :meth:`detect` raises :class:`ModelLoadError` and
    the pipeline falls back to :class:`OpenCVDetector`.

    It uses two outputs: ``blk`` (text blocks → regions) and ``seg`` (per-pixel
    text probability → a page text mask, returned by :meth:`detect_with_mask`
    so restoration erases only text ink instead of whole boxes).
    """

    model_id = "ctd"
    weights = CTD_ONNX

    def __init__(self, *, device: str = "cpu", confidence_threshold: float = 0.2,
                 nms_threshold: float = 0.35, input_size: int = 1024,
                 mask_threshold: float = 0.3, allow_download: bool = True,
                 cache_root: Path | None = None, opener: Opener | None = None) -> None:
        # ``device`` is accepted for factory uniformity; pip OpenCV's dnn module
        # has no CUDA backend, so CTD always runs on CPU (~1.3 s/page).
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.input_size = input_size
        self.mask_threshold = mask_threshold
        self.allow_download = allow_download
        self.cache_root = cache_root
        self._opener = opener
        self._net = None
        self._lock = threading.Lock()  # cv2.dnn.Net is not safe to share across threads

    def download_notice(self) -> str | None:
        """Return a user-facing message if :meth:`detect` will download weights."""
        if self._net is not None or not self.allow_download:
            return None
        if is_cached(self.weights, self.cache_root):
            return None
        return (f"Downloading the CTD text detector ({self.weights.size_mb} MB, "
                "first run only)...")

    def _load(self):  # noqa: ANN202 - returns cv2.dnn.Net
        path = ensure_weights(self.weights, allow_download=self.allow_download,
                              cache_root=self.cache_root, opener=self._opener)
        return _read_net(path, "CTD")

    def _forward(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Run the network on an RGB page; return ``(blk, seg, scale)``."""
        import cv2

        canvas, scale = letterbox(rgb, self.input_size)
        blob = cv2.dnn.blobFromImage(canvas, scalefactor=1 / 255.0, swapRB=False)
        with self._lock:
            if self._net is None:
                self._net = self._load()
            self._net.setInput(blob, "images")
            blk, seg = self._net.forward(["blk", "seg"])
        return blk, seg, scale

    def detect(self, image: Image) -> list[TextRegion]:
        """Detect text blocks on ``image`` and return them in reading order."""
        regions, _ = self.detect_with_mask(image)
        return regions

    def detect_with_mask(self, image: Image) -> tuple[list[TextRegion], np.ndarray]:
        """Detect text blocks and return them with the page's pixel text mask.

        Returns:
            ``(regions, text_mask)``: regions in reading order, and a ``uint8``
            ``(height, width)`` mask where 255 marks text ink anywhere on the
            page (including text outside any region, e.g. margin notes; the
            restoration step clips it to the regions being replaced).
        """
        rgb = np.asarray(image.convert("RGB"))
        blk, seg, scale = self._forward(rgb)
        height, width = rgb.shape[:2]
        scored = decode_ctd_blocks(blk, scale=scale, image_size=(width, height),
                                   confidence_threshold=self.confidence_threshold,
                                   nms_threshold=self.nms_threshold)
        score_of = {box: score for box, score in scored}
        ordered = sort_reading_order([box for box, _ in scored], height)
        regions = [TextRegion(id=i, bbox=box, orientation=orientation_from_box(box),
                              kind=RegionKind.DIALOGUE, confidence=score_of[box])
                   for i, box in enumerate(ordered)]
        mask = seg_to_page_mask(seg, scale=scale, image_size=(width, height),
                                threshold=self.mask_threshold)
        return regions, mask


def has_mask_ink(box: BBox, mask: np.ndarray) -> bool:
    """Whether ``mask`` marks enough text in ``box`` for the app to erase only that.

    Same pixels and threshold as
    :func:`~image_translator.pipeline.cropper.build_restoration_mask`, which
    erases the whole box when this is False.
    """
    left, top, right, bottom = box.to_int_tuple()
    area = mask[max(0, top):max(0, bottom + 1), max(0, left):max(0, right + 1)]
    return bool(np.count_nonzero(area) >= MIN_MASK_PIXELS)


class DetV4Detector:
    """Inksight 4: our own text detector (det-v4, round 6), run with ``cv2.dnn`` on CPU.

    Compared with CTD it rarely joins neighbouring bubbles into one box
    (``docs/features/detector-training.md``, "Test-set results"). A box in which
    the network marks no letters is dropped: those are mostly patterned art, and
    the app would erase the whole box.

    The weights are not published yet, so :meth:`detect` raises
    :class:`ModelLoadError` unless the file is already in the model cache; the
    pipeline then falls back to CTD.
    """

    model_id = "det_v4"
    weights = DET_V4_ONNX

    def __init__(self, *, device: str = "cpu", confidence_threshold: float = 0.3,
                 mask_threshold: float = 0.5, cache_root: Path | None = None) -> None:
        self.device = device  # unused (cv2.dnn runs on CPU), kept for factory uniformity
        self.confidence_threshold = confidence_threshold
        self.mask_threshold = mask_threshold
        self.cache_root = cache_root
        self._net = None
        self._lock = threading.Lock()  # cv2.dnn.Net is not safe to share across threads

    @classmethod
    def is_installed(cls, cache_root: Path | None = None) -> bool:
        """Whether the weights file is in the model cache (size check only)."""
        return is_cached(cls.weights, cache_root)

    def _load(self):  # noqa: ANN202 - returns cv2.dnn.Net
        return _read_net(ensure_weights(self.weights, cache_root=self.cache_root), "Inksight 4")

    def detect(self, image: Image) -> list[TextRegion]:
        """Detect text blocks on ``image`` and return them in reading order."""
        regions, _ = self.detect_with_mask(image)
        return regions

    def detect_with_mask(self, image: Image) -> tuple[list[TextRegion], np.ndarray]:
        """Detect text blocks and return them with the page's pixel text mask.

        Returns:
            ``(regions, text_mask)`` as in :meth:`CTDDetector.detect_with_mask`.

        Raises:
            ModelLoadError: The weights file is missing, is the wrong file, or
                can't be loaded.
        """
        from .text_net import STRIDES, decode_boxes, prepare_page, to_page

        page = prepare_page(np.asarray(image.convert("L")))
        names = ["mask"] + [f"{kind}_{stride}" for stride in STRIDES
                            for kind in ("score", "distance", "centerness")]
        with self._lock:
            if self._net is None:
                self._net = self._load()
            self._net.setInput(page.image[None, None], "gray")
            out = dict(zip(names, self._net.forward(names), strict=True))
        boxes, scores = decode_boxes(
            [out[f"score_{s}"][0, 0] for s in STRIDES],
            [out[f"distance_{s}"][0] for s in STRIDES],
            [out[f"centerness_{s}"][0, 0] for s in STRIDES],
            score_threshold=self.confidence_threshold)
        found = to_page(page, boxes, scores, out["mask"][0, 0])
        mask = np.where(found.mask > self.mask_threshold, 255, 0).astype(np.uint8)
        score_of = {}
        for (x0, y0, x1, y1), score in zip(found.boxes.tolist(), found.scores.tolist(),
                                           strict=True):
            box = BBox(x0, y0, x1 - x0, y1 - y0)
            if has_mask_ink(box, mask):
                score_of[box] = score
        regions = [TextRegion(id=i, bbox=box, orientation=orientation_from_box(box),
                              kind=RegionKind.DIALOGUE, confidence=score_of[box])
                   for i, box in enumerate(sort_reading_order(list(score_of), mask.shape[0]))]
        return regions, mask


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

        return [TextRegion(id=i, bbox=box, orientation=orientation_from_box(box),
                           kind=RegionKind.DIALOGUE, confidence=0.5)
                for i, box in enumerate(sort_reading_order(boxes, h))]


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
