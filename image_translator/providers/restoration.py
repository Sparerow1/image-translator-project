"""Image-restoration (inpainting) providers: big-LaMa, OpenCV fallback, fake.

The default is the anime-manga **big-LaMa** model (IOPaint's TorchScript
export, MIT), loaded with ``torch.jit.load``: no LaMa model code is needed or
copied (``docs/DECISIONS.md`` D3). Its weights download on first use, like
CTD's. ``OpenCVInpaintRestorer`` needs no weights and is the automatic
fallback; ``FakeRestorer`` is a deterministic mask-fill for tests.

LaMa MPE and AOT were removed on 2026-12-14: neither has a GPL-safe model.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..errors import ModelLoadError, ProviderUnavailableError
from .weights import BIG_LAMA_MANGA, Opener, ensure_weights, is_cached

if TYPE_CHECKING:
    from PIL.Image import Image

logger = logging.getLogger(__name__)

Box = tuple[int, int, int, int]  # left, top, right, bottom (exclusive)


def grow_mask(mask: np.ndarray, px: int) -> np.ndarray:
    """Return ``mask`` (``uint8``, >0 = masked) dilated by ``px`` pixels as 0/255."""
    import cv2

    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    if px <= 0:
        return binary
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(binary, kernel)


def _area(box: Box) -> int:
    return (box[2] - box[0]) * (box[3] - box[1])


def _union(a: Box, b: Box) -> Box:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def plan_crops(mask: np.ndarray, *, margin: int, merge_slack: float = 1.0) -> list[Box]:
    """Group the masked pixels into page crops to inpaint one at a time.

    Each connected blob of the mask gets its bounding box plus ``margin``
    pixels of surrounding context (clipped to the page). Two crops are merged
    only when their union is no bigger than ``merge_slack`` times their
    combined area, i.e. when they mostly overlap. Merging everything that
    touches would snowball into one page-sized crop, which on CPU costs far
    more than several small ones (inference time grows with crop area).

    Args:
        mask: ``uint8`` ``(H, W)`` mask, >0 = to inpaint.
        margin: Context pixels to add around each blob.
        merge_slack: Merge two crops when ``area(union) <= merge_slack *
            (area(a) + area(b))``.

    Returns:
        ``(left, top, right, bottom)`` boxes (right/bottom exclusive), sorted
        top-to-bottom then left-to-right. Empty if nothing is masked.
    """
    import cv2

    height, width = mask.shape
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8), connectivity=8)
    boxes: list[Box] = []
    for i in range(1, count):
        x, y, w, h = (int(v) for v in stats[i, :4])
        boxes.append((max(0, x - margin), max(0, y - margin),
                      min(width, x + w + margin), min(height, y + h + margin)))
    merged = True
    while merged:
        merged = False
        out: list[Box] = []
        for box in boxes:
            for j, other in enumerate(out):
                union = _union(box, other)
                if _area(union) <= merge_slack * (_area(box) + _area(other)):
                    out[j] = union
                    merged = True
                    break
            else:
                out.append(box)
        boxes = out
    return sorted(boxes, key=lambda b: (b[1], b[0]))


def feather_alpha(inner: np.ndarray, outer: np.ndarray, blur_px: int) -> np.ndarray:
    """Blend weights for pasting an inpainted page back over the original.

    1 inside ``inner`` (fully replaced), fading towards 0 across the band out
    to ``outer``, and exactly 0 outside ``outer`` (never touched).

    Args:
        inner: ``uint8`` mask that must be fully replaced (>0).
        outer: ``uint8`` mask containing ``inner`` plus the feather band.
        blur_px: Width of the band; 0 gives a hard edge.

    Returns:
        ``float32`` ``(H, W)`` array in ``[0, 1]``.
    """
    import cv2

    alpha = (inner > 0).astype(np.float32)
    if blur_px > 0:
        k = 2 * blur_px + 1
        alpha = np.maximum(alpha, cv2.GaussianBlur(alpha, (k, k), 0))
    return np.where(outer > 0, alpha, 0.0).astype(np.float32)


PLAIN_MARGINS_PX = (11, 8, 6, 5)
"""How far :func:`fill_plain` grows the text, widest first."""
_RING_PX = 3


def fill_plain(rgb: np.ndarray, mask: np.ndarray, tolerance: int = 16) -> np.ndarray:
    """Paint over the text that stands on one flat colour, such as a white bubble.

    Each patch of text, grown by a few pixels, is filled with the median colour of a thin
    ring around it if the whole ring has nearly that colour. A wide margin joins the letters
    of a bubble and covers their soft edges; what fails there, mostly because the bubble's
    outline is close, is tried again with narrower margins. Letters the mask missed in part
    show up in the ring, so they are not filled.

    Args:
        rgb: ``uint8`` ``(H, W, 3)`` page, changed in place.
        mask: ``uint8`` ``(H, W)`` text mask, >0 = text, not grown.
        tolerance: Largest difference from the ring's colour (0..255) in any channel. Below
            0 nothing is filled.

    Returns:
        ``mask`` without the text that was painted over.
    """
    import cv2

    left = mask.copy()
    if tolerance < 0:
        return left
    for margin in PLAIN_MARGINS_PX:
        grown = grow_mask(left, margin)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
        for i in range(1, count):
            x, y, w, h = (int(v) for v in stats[i, :4])
            area = np.s_[max(0, y - _RING_PX):y + h + _RING_PX,
                         max(0, x - _RING_PX):x + w + _RING_PX]
            patch = labels[area] == i
            ring = (grow_mask(patch.astype(np.uint8), _RING_PX) > 0) & (grown[area] == 0)
            around = rgb[area][ring].astype(np.int16)
            if not len(around):
                continue
            colour = np.median(around, axis=0).round().astype(np.int16)
            if np.abs(around - colour).max() <= tolerance:
                rgb[area][patch] = colour
                left[area][patch] = 0
    return left


class LaMaMangaRestorer:
    """Anime-manga big-LaMa inpainter (default restorer, id ``lama_manga``).

    Works on **crops around each masked area**, not the whole page, so a
    CPU-only machine stays at a few seconds per page (whole-page big-LaMa on
    CPU took ~22 s in the 2026-12-11 spike). Steps for one page:

    0. Paint over the text on flat colours (:func:`fill_plain`): faster than the
       model, and cleaner, as the model sometimes leaves smudges or invents lines
       there. The other steps are for the rest; without any, the model isn't loaded.
    1. Grow the mask by ``mask_dilate_px`` so anti-aliased letter edges are
       covered (the mask builder deliberately doesn't dilate).
    2. :func:`plan_crops` with ``crop_margin_px`` of context. Crops are
       filled one after another, each from the page *as filled so far*, so a
       crop overlapping an earlier one sees clean neighbours instead of text.
    3. Each crop larger than ``inpaint_size`` on its long side is scaled down
       for the model and back up afterwards; padded to a multiple of 8.
    4. Paste the result back: fully inside the grown mask, blended across a
       further ``mask_blur_px`` band (the model redraws that band too) so the
       seam doesn't show. Everything beyond the band is untouched.

    The weights (~206 MB) download on first use and are SHA-256-checked. If
    they are unavailable, torch is missing, or inference fails (e.g. GPU out
    of memory), :meth:`inpaint` raises and the pipeline falls back to
    :class:`OpenCVInpaintRestorer`.
    """

    model_id = "lama_manga"
    weights = BIG_LAMA_MANGA

    def __init__(self, *, device: str = "cpu", mask_dilate_px: int = 8,
                 mask_blur_px: int = 3, inpaint_size: int = 1024,
                 crop_margin_px: int = 64, plain_tolerance: int = 16,
                 allow_download: bool = True, cache_root: Path | None = None,
                 opener: Opener | None = None) -> None:
        self.device = device
        self.mask_dilate_px = mask_dilate_px
        self.mask_blur_px = mask_blur_px
        self.inpaint_size = inpaint_size
        self.crop_margin_px = crop_margin_px
        self.plain_tolerance = plain_tolerance
        self.allow_download = allow_download
        self.cache_root = cache_root
        self._opener = opener
        self._model = None
        self._lock = threading.Lock()

    def download_notice(self) -> str | None:
        """Return a user-facing message if :meth:`inpaint` will download weights."""
        if self._model is not None or not self.allow_download:
            return None
        if is_cached(self.weights, self.cache_root):
            return None
        return (f"Downloading the LaMa inpainting model ({self.weights.size_mb} MB, "
                "first run only)...")

    def _load(self):  # noqa: ANN202 - returns a TorchScript module
        try:
            import torch
        except ImportError as exc:
            raise ProviderUnavailableError(
                "The LaMa restorer needs PyTorch. Install 'image-translator[restore]'."
            ) from exc
        path = ensure_weights(self.weights, allow_download=self.allow_download,
                              cache_root=self.cache_root, opener=self._opener)
        try:
            model = torch.jit.load(str(path), map_location=self.device)
        except (RuntimeError, ValueError) as exc:
            raise ModelLoadError(f"Could not load LaMa weights from {path}: {exc}") from exc
        model.eval()
        return model

    def _run_model(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Inpaint one ``uint8`` RGB crop where ``mask`` > 0; return ``uint8`` RGB."""
        import torch

        height, width = mask.shape
        pad_h, pad_w = (-height) % 8, (-width) % 8
        rgb_p = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="symmetric")
        mask_p = np.pad(mask, ((0, pad_h), (0, pad_w)), mode="symmetric")
        image_t = torch.from_numpy(rgb_p).permute(2, 0, 1)[None].float().div(255)
        mask_t = torch.from_numpy((mask_p > 0).astype(np.float32))[None, None]
        try:
            with torch.inference_mode():
                out = self._model(image_t.to(self.device), mask_t.to(self.device))
        except (RuntimeError, torch.jit.Error) as exc:  # e.g. CUDA out of memory
            raise ProviderUnavailableError(f"LaMa inference failed: {exc}") from exc
        out = out[0].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
        return out[:height, :width]

    def _inpaint_crop(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Inpaint a crop, scaling it to ``inpaint_size`` if it is larger."""
        import cv2

        height, width = mask.shape
        scale = self.inpaint_size / max(height, width)
        if scale >= 1:
            return self._run_model(rgb, mask)
        small = (max(1, round(width * scale)), max(1, round(height * scale)))
        out = self._run_model(cv2.resize(rgb, small, interpolation=cv2.INTER_AREA),
                              cv2.resize(mask, small, interpolation=cv2.INTER_NEAREST))
        return cv2.resize(out, (width, height), interpolation=cv2.INTER_CUBIC)

    def inpaint(self, image: Image, mask: Image) -> Image:
        """Return ``image`` with the masked text painted over or redrawn by big-LaMa."""
        from PIL import Image as PILImage

        source = np.array(image.convert("RGB"))
        raw = fill_plain(source, np.asarray(mask.convert("L")), self.plain_tolerance)
        # ``inner`` is fully replaced; the model also redraws an extra
        # ``mask_blur_px`` band (``outer``) that is blended for a soft seam.
        inner = grow_mask(raw, self.mask_dilate_px)
        outer = grow_mask(raw, self.mask_dilate_px + max(0, self.mask_blur_px))
        crops = plan_crops(outer, margin=self.crop_margin_px)
        if not crops:
            return PILImage.fromarray(source)

        with self._lock:
            if self._model is None:
                self._model = self._load()
            filled = source.copy()
            for left, top, right, bottom in crops:
                region = outer[top:bottom, left:right]
                # Read from the page as filled so far, so overlapping crops see
                # clean neighbours instead of the original text.
                patch = self._inpaint_crop(filled[top:bottom, left:right], region)
                view = filled[top:bottom, left:right]
                view[region > 0] = patch[region > 0]

        alpha = feather_alpha(inner, outer, self.mask_blur_px)[..., None]
        result = filled * alpha + source * (1 - alpha)
        return PILImage.fromarray(np.clip(result.round(), 0, 255).astype(np.uint8))


class OpenCVInpaintRestorer:
    """Weightless inpainting using ``cv2.inpaint`` (Telea / Navier–Stokes).

    Needs **no model weights and no network** — real text removal that works
    fully offline. Lower fidelity than LaMa on complex art, but solid for the
    flat backgrounds inside most speech bubbles.
    """

    model_id = "opencv_inpaint"

    def __init__(self, *, mask_dilate_px: int = 6, radius: int = 3,
                 method: str = "telea") -> None:
        self.mask_dilate_px = mask_dilate_px
        self.radius = radius
        self.method = method

    def inpaint(self, image: Image, mask: Image) -> Image:
        import cv2
        import numpy as np
        from PIL import Image as PILImage

        rgb = np.asarray(image.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        mask_arr = np.asarray(mask.convert("L"))
        if self.mask_dilate_px > 0:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (self.mask_dilate_px * 2 + 1, self.mask_dilate_px * 2 + 1))
            mask_arr = cv2.dilate(mask_arr, kernel)
        flag = cv2.INPAINT_NS if self.method == "ns" else cv2.INPAINT_TELEA
        result = cv2.inpaint(bgr, mask_arr, self.radius, flag)
        out = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
        return PILImage.fromarray(out)


class FakeRestorer:
    """Fills masked pixels with white; deterministic, dependency-light.

    Good enough for tests and offline runs: typeset renders onto the cleared
    region and the output asserts on structure, not inpaint fidelity.
    """

    model_id = "fake_restorer"

    def inpaint(self, image: Image, mask: Image) -> Image:
        from PIL import Image as PILImage

        base = image.convert("RGB")
        white = PILImage.new("RGB", base.size, (255, 255, 255))
        return PILImage.composite(white, base, mask.convert("L"))
