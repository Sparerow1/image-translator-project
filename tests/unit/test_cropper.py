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


# --- restoration mask with a pixel text mask (CTD seg) ------------------------
def _ink_mask(shape=(400, 300)):
    import numpy as np

    return np.zeros(shape, dtype=np.uint8)


def test_restoration_mask_erases_only_ink_inside_region():
    ink = _ink_mask()
    ink[50:60, 30:40] = 255          # text stroke inside the region
    region = TextRegion(id=0, bbox=BBox(10, 10, 80, 120))
    mask = build_restoration_mask(_page(), [region], ink)
    assert mask.getpixel((35, 55)) == 255     # ink erased
    assert mask.getpixel((15, 15)) == 0       # rest of the box kept
    assert mask.getpixel((85, 125)) == 0


def test_restoration_mask_ignores_ink_outside_regions():
    ink = _ink_mask()
    ink[50:60, 30:40] = 255
    ink[300:320, 200:220] = 255      # e.g. untranslated SFX / margin note
    region = TextRegion(id=0, bbox=BBox(10, 10, 80, 120))
    mask = build_restoration_mask(_page(), [region], ink)
    assert mask.getpixel((210, 310)) == 0


def test_restoration_mask_clips_ink_to_region_box():
    ink = _ink_mask()
    ink[50:60, 0:200] = 255          # stroke running past the box edge
    region = TextRegion(id=0, bbox=BBox(10, 10, 80, 120))
    mask = build_restoration_mask(_page(), [region], ink)
    assert mask.getpixel((50, 55)) == 255
    assert mask.getpixel((150, 55)) == 0


def test_restoration_mask_fills_box_with_no_ink():
    # E.g. a box the user drew in review over text CTD's mask missed.
    ink = _ink_mask()
    region = TextRegion(id=0, bbox=BBox(10, 10, 80, 120))
    mask = build_restoration_mask(_page(), [region], ink)
    assert mask.getpixel((15, 15)) == 255
    assert mask.getpixel((85, 125)) == 255


def test_restoration_mask_treats_a_few_noise_pixels_as_no_ink():
    ink = _ink_mask()
    ink[20, 20] = 255
    region = TextRegion(id=0, bbox=BBox(10, 10, 80, 120))
    mask = build_restoration_mask(_page(), [region], ink)
    assert mask.getpixel((80, 100)) == 255    # whole box, not one pixel


def test_restoration_mask_uses_mask_per_furigana_box():
    ink = _ink_mask()
    ink[100:110, 110:120] = 255       # ink in the main column only
    region = TextRegion(id=0, bbox=BBox(100, 0, 40, 200),
                        orientation=Orientation.VERTICAL,
                        furigana_regions=(BBox(142, 0, 12, 200),))
    mask = build_restoration_mask(_page(), [region], ink)
    assert mask.getpixel((115, 105)) == 255
    assert mask.getpixel((130, 150)) == 0     # main box: only its ink
    assert mask.getpixel((146, 100)) == 255   # furigana box had no ink -> whole


def test_restoration_mask_with_mismatched_mask_falls_back_to_boxes():
    ink = _ink_mask(shape=(10, 10))
    region = TextRegion(id=0, bbox=BBox(10, 10, 80, 120))
    mask = build_restoration_mask(_page(), [region], ink)
    assert mask.getpixel((15, 15)) == 255


def test_restoration_mask_clips_regions_off_the_page():
    region = TextRegion(id=0, bbox=BBox(280, 380, 100, 100))
    mask = build_restoration_mask(_page(), [region], _ink_mask())
    assert mask.size == (300, 400)
    assert mask.getpixel((299, 399)) == 255
