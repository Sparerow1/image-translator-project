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


def build_restoration_mask(image: Image, regions: list[TextRegion]) -> Image:
    """Build a white-on-black mask marking all dialogue/SFX text regions.

    Furigana sub-regions are included in the mask so their ink is also cleared
    during inpainting, even though they are not OCR'd.
    """
    from PIL import Image as PILImage
    from PIL import ImageDraw

    mask = PILImage.new("L", image.size, 0)
    draw = ImageDraw.Draw(mask)
    for region in regions:
        left, top, right, bottom = region.bbox.to_int_tuple()
        draw.rectangle((left, top, right, bottom), fill=255)
        for furigana in region.furigana_regions:
            fl, ft, fr, fb = furigana.to_int_tuple()
            draw.rectangle((fl, ft, fr, fb), fill=255)
    return mask
