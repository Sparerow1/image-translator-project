"""Unit tests for region cropping, furigana exclusion, and mask building."""

from __future__ import annotations

from PIL import Image

from image_translator.models.enums import Orientation
from image_translator.models.geometry import BBox
from image_translator.models.regions import TextRegion
from image_translator.pipeline.cropper import (
    CropConfig,
    build_ocr_crops,
    build_restoration_mask,
    crop_region,
)


def _page():
    return Image.new("RGB", (300, 400), (255, 255, 255))


def test_build_ocr_crops_one_per_region():
    regions = [TextRegion(id=0, bbox=BBox(10, 10, 50, 60)),
               TextRegion(id=1, bbox=BBox(100, 100, 40, 50))]
    crops = build_ocr_crops(_page(), regions)
    assert [c.region_id for c in crops] == [0, 1]
    assert all(not c.is_furigana for c in crops)


def test_furigana_regions_excluded_from_ocr_crop():
    region = TextRegion(id=5, bbox=BBox(100, 0, 40, 200),
                        orientation=Orientation.VERTICAL,
                        furigana_regions=(BBox(142, 0, 12, 200),))
    crops = build_ocr_crops(_page(), [region])
    # Exactly one crop (the main region); furigana never becomes a crop.
    assert len(crops) == 1
    assert crops[0].region_id == 5
    assert crops[0].is_furigana is False


def test_vertical_region_is_rotated_for_ocr():
    region = TextRegion(id=0, bbox=BBox(10, 10, 20, 100),
                        orientation=Orientation.VERTICAL)
    crop = crop_region(_page(), region, CropConfig())
    # After -90 rotation a tall region becomes wider than tall.
    assert crop.size[0] >= crop.size[1]


def test_restoration_mask_includes_furigana():
    region = TextRegion(id=0, bbox=BBox(100, 0, 40, 200),
                        orientation=Orientation.VERTICAL,
                        furigana_regions=(BBox(142, 0, 12, 200),))
    mask = build_restoration_mask(_page(), [region])
    assert mask.mode == "L"
    # A pixel inside the furigana column should be masked (white).
    assert mask.getpixel((146, 100)) == 255
    # A pixel inside the main column should be masked too.
    assert mask.getpixel((120, 100)) == 255
    # A pixel far outside any region should be unmasked.
    assert mask.getpixel((5, 5)) == 0
