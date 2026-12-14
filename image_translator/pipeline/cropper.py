"""Region cropping and mask building for OCR and restoration.

Furigana sub-regions are filtered out here, at crop time, rather than by
mutating the detector's output (``python-backend``). Vertical regions are
optionally rotated so horizontal-only recognizers can read them.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..models.enums import Orientation
from ..models.regions import RegionCrop, TextRegion

if TYPE_CHECKING:
    import numpy as np
    from PIL.Image import Image

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CropConfig:
    """Crop tunables (``PLAN.md`` model registry ``crop``)."""

    padding_px: int = 4
    normalize_height: int = 48
    preserve_aspect: bool = True
    vertical_rotate: bool = True


def crop_region(image: Image, region: TextRegion, config: CropConfig) -> Image:
    """Crop a single region from ``image`` with padding (no resize)."""
    width, height = image.size
    box = region.bbox.padded(config.padding_px, max_width=width, max_height=height)
    left, top, right, bottom = box.to_int_tuple()
    crop = image.crop((left, top, max(right, left + 1), max(bottom, top + 1)))
    if config.vertical_rotate and region.orientation is Orientation.VERTICAL:
        crop = crop.rotate(-90, expand=True)
    return crop


def build_ocr_crops(image: Image, regions: list[TextRegion],
                    config: CropConfig | None = None) -> list[RegionCrop]:
    """Crop every region for OCR, excluding furigana sub-regions.

    Furigana columns are *never* emitted as crops; the OCR stage therefore only
    ever sees main text (``PLAN.md`` furigana handling). The returned crops are
    in the same order as ``regions``.
    """
    cfg = config or CropConfig()
    crops: list[RegionCrop] = []
    for region in regions:
        crop_img = crop_region(image, region, cfg)
        crops.append(
            RegionCrop(region_id=region.id, image=crop_img,
                       orientation=region.orientation, is_furigana=False)
        )
    return crops


# A rectangle needs at least this many pixel-mask pixels to count as "has
# text ink"; fewer (noise, or a box the user drew over empty art) falls back to
# erasing the whole box.
MIN_MASK_PIXELS = 8


def build_restoration_mask(image: Image, regions: list[TextRegion],
                           text_mask: np.ndarray | None = None, *,
                           min_mask_pixels: int = MIN_MASK_PIXELS) -> Image:
    """Build a white-on-black mask of the text to erase in ``regions``.

    With a pixel ``text_mask`` (e.g. from CTD's ``seg`` output), only text ink
    *inside* each region's box (and its furigana boxes) is marked, so the
    bubble outline and surrounding art are kept. Ink outside every region
    (untranslated SFX, margin notes) is never erased. A box with no ink in the
    mask — or every box when there is no mask, e.g. with the OpenCV detector —
    is marked whole, as before.

    Furigana sub-regions are included so their ink is also cleared during
    inpainting, even though they are not OCR'd. Growing the mask to cover
    anti-aliased edges is left to the restorer (its ``mask_dilate_px``).

    Args:
        image: The page (only its size is used).
        regions: The regions whose text will be replaced.
        text_mask: Optional ``uint8`` ``(height, width)`` page mask, 255 = text.
            Ignored if its shape doesn't match the page.
        min_mask_pixels: Fewest ink pixels for a box to use the pixel mask.

    Returns:
        A mode ``"L"`` image the size of ``image``: 255 = erase, 0 = keep.
    """
    import numpy as np
    from PIL import Image as PILImage

    width, height = image.size
    if text_mask is not None and text_mask.shape != (height, width):
        logger.warning("Text mask shape %s doesn't match page %sx%s; using boxes",
                       text_mask.shape, width, height)
        text_mask = None

    out = np.zeros((height, width), dtype=np.uint8)
    for region in regions:
        for box in (region.bbox, *region.furigana_regions):
            left, top, right, bottom = box.to_int_tuple()
            # Inclusive right/bottom edges, matching the old rectangle fill.
            x0, y0 = max(0, left), max(0, top)
            x1, y1 = min(width, right + 1), min(height, bottom + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            ink = None if text_mask is None else text_mask[y0:y1, x0:x1]
            if ink is not None and np.count_nonzero(ink) >= min_mask_pixels:
                np.maximum(out[y0:y1, x0:x1], np.where(ink > 0, 255, 0).astype(np.uint8),
                           out=out[y0:y1, x0:x1])
            else:
                out[y0:y1, x0:x1] = 255
    return PILImage.fromarray(out)  # 2-D uint8 -> mode "L"
