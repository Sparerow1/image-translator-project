"""Unit tests for the weightless OpenCV detection and inpainting providers."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from image_translator.models.enums import Orientation
from image_translator.providers.detection import OpenCVDetector
from image_translator.providers.restoration import OpenCVInpaintRestorer


def _page_with_speech_bubbles() -> Image.Image:
    """White page with two outlined speech bubbles containing dark text marks.

    The detector flood-fills the page background and keeps the enclosed white
    bubble interiors. A wide bubble -> horizontal region; a tall bubble ->
    vertical region.
    """
    img = Image.new("RGB", (400, 520), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Wide bubble (horizontal) with a row of glyph marks inside.
    draw.rectangle([40, 40, 320, 160], outline=(0, 0, 0), width=5)
    for x in range(70, 300, 22):
        draw.rectangle([x, 80, x + 12, 120], fill=(0, 0, 0))
    # Tall bubble (vertical) with a column of glyph marks inside.
    draw.rectangle([70, 230, 190, 480], outline=(0, 0, 0), width=5)
    for y in range(250, 460, 22):
        draw.rectangle([110, y, 150, y + 12], fill=(0, 0, 0))
    return img


def test_opencv_detector_finds_bubble_regions():
    regions = OpenCVDetector().detect(_page_with_speech_bubbles())
    assert len(regions) >= 2
    assert all(r.bbox.area > 0 for r in regions)
    assert all(0.0 <= r.confidence <= 1.0 for r in regions)


def test_opencv_detector_infers_orientation_from_aspect():
    regions = OpenCVDetector().detect(_page_with_speech_bubbles())
    orientations = {r.orientation for r in regions}
    # The wide and tall bubbles should produce both orientations.
    assert Orientation.HORIZONTAL in orientations
    assert Orientation.VERTICAL in orientations


def test_opencv_detector_blank_page_returns_no_regions():
    blank = Image.new("RGB", (200, 200), (255, 255, 255))
    assert OpenCVDetector().detect(blank) == []


def test_opencv_detector_ignores_empty_bubble():
    # An enclosed white region with no text inside must not be a text region.
    img = Image.new("RGB", (300, 300), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([50, 50, 250, 250], outline=(0, 0, 0), width=5)  # empty bubble
    assert OpenCVDetector().detect(img) == []


def test_opencv_inpaint_clears_masked_text():
    img = Image.new("RGB", (100, 100), (255, 255, 255))
    arr = np.asarray(img).copy()
    arr[40:60, 40:60] = 0  # black square = "text"
    img = Image.fromarray(arr)

    mask = Image.new("L", (100, 100), 0)
    marr = np.asarray(mask).copy()
    marr[40:60, 40:60] = 255
    mask = Image.fromarray(marr)

    out = OpenCVInpaintRestorer(mask_dilate_px=3).inpaint(img, mask)
    assert out.size == img.size
    region = np.asarray(out.convert("L"))[45:55, 45:55]
    # The black square should be filled from the white surroundings.
    assert region.mean() > 200


def test_opencv_inpaint_preserves_unmasked_pixels():
    img = Image.new("RGB", (60, 60), (120, 130, 140))
    mask = Image.new("L", (60, 60), 0)  # nothing masked
    out = OpenCVInpaintRestorer().inpaint(img, mask)
    assert np.asarray(out)[0, 0].tolist() == [120, 130, 140]


@pytest.mark.parametrize("method", ["telea", "ns"])
def test_opencv_inpaint_methods_run(method):
    img = Image.new("RGB", (40, 40), (255, 255, 255))
    mask = Image.new("L", (40, 40), 0)
    out = OpenCVInpaintRestorer(method=method).inpaint(img, mask)
    assert out.size == (40, 40)
