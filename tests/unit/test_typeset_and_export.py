"""Unit tests for layout, font analysis, char-limit estimation, and export."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from image_translator.errors import PipelineError
from image_translator.models.enums import Orientation
from image_translator.models.geometry import BBox
from image_translator.models.regions import (
    OCRResult,
    TextRegion,
    TranslatedRegion,
    TranslationResult,
)
from image_translator.pipeline.export import export_image, output_path_for
from image_translator.typeset.engine import TypesetEngine, estimate_char_limit
from image_translator.typeset.font_analyzer import analyze_region
from image_translator.typeset.layout import DEFAULT_SIZE_RANGE, FontResolver, layout_text


def test_layout_fits_within_size_range():
    resolver = FontResolver()
    result = layout_text("Hello there friend", BBox(0, 0, 120, 60),
                         Orientation.HORIZONTAL, resolver)
    lo, hi = DEFAULT_SIZE_RANGE
    assert lo <= result.font_size <= hi
    assert result.lines


def test_smaller_box_yields_smaller_or_equal_font():
    resolver = FontResolver()
    big = layout_text("Hello", BBox(0, 0, 300, 200), Orientation.HORIZONTAL, resolver)
    small = layout_text("Hello", BBox(0, 0, 60, 30), Orientation.HORIZONTAL, resolver)
    assert small.font_size <= big.font_size


def test_vertical_layout_produces_columns():
    resolver = FontResolver()
    result = layout_text("一二三四五六", BBox(0, 0, 80, 200),
                         Orientation.VERTICAL, resolver)
    assert result.orientation is Orientation.VERTICAL
    assert all(isinstance(col, str) for col in result.lines)


def test_translated_text_is_typeset_horizontally_for_en_and_zh():
    from image_translator.typeset.engine import _target_orientation
    assert _target_orientation("en") is Orientation.HORIZONTAL
    assert _target_orientation("zh") is Orientation.HORIZONTAL


def test_vertical_source_region_renders_without_error():
    # A vertical (manga) source bubble must still typeset its English/Chinese
    # translation horizontally, not stack Latin letters vertically.
    from image_translator.models.geometry import BBox as _BBox
    from image_translator.models.regions import (
        OCRResult,
        TextRegion,
        TranslatedRegion,
        TranslationResult,
    )
    from image_translator.typeset.engine import TypesetEngine

    region = TextRegion(id=0, bbox=_BBox(10, 10, 80, 200),
                        orientation=Orientation.VERTICAL)
    tr = TranslatedRegion(
        region=region, ocr=OCRResult(text="こんにちは"),
        translation=TranslationResult(text="Hello there"), target_lang="en")
    page = Image.new("RGB", (120, 240), (255, 255, 255))
    out = TypesetEngine().render_page(page, page, [tr])
    assert out.size == (120, 240)


def test_estimate_char_limit_positive():
    assert estimate_char_limit(BBox(0, 0, 100, 100), Orientation.HORIZONTAL) > 0
    assert estimate_char_limit(BBox(0, 0, 100, 100), Orientation.VERTICAL) > 0


def test_analyze_region_dark_text_on_light_bg():
    img = Image.new("RGB", (50, 50), (255, 255, 255))
    for x in range(10, 40):
        for y in range(20, 30):
            img.putpixel((x, y), (0, 0, 0))
    profile = analyze_region(img, Orientation.HORIZONTAL)
    assert sum(profile.text_color) < 200  # ink is dark


def test_export_png_and_jpg(tmp_path):
    img = Image.new("RGB", (20, 20), (10, 20, 30))
    png = export_image(img, tmp_path / "a.png")
    jpg = export_image(img, tmp_path / "a.jpg")
    assert png.exists() and jpg.exists()


def test_export_rejects_unknown_format(tmp_path):
    with pytest.raises(PipelineError):
        export_image(Image.new("RGB", (5, 5)), tmp_path / "a.gif")


def test_output_path_for_derives_name():
    out = output_path_for(Path("/x/page.png"), Path("/out"))
    assert out == Path("/out/page_translated.png")


def _drawn_rows(text, box, lang="en"):
    """Top and bottom row of the ink drawn for ``text`` in ``box``."""
    import numpy as np

    page = Image.new("RGB", (400, 500), "white")
    tr = TranslatedRegion(region=TextRegion(id=0, bbox=box), ocr=OCRResult(text="x"),
                          translation=TranslationResult(text=text), target_lang=lang)
    out = np.asarray(TypesetEngine().render_page(page, page, [tr]).convert("L"))
    rows, cols = (out < 200).nonzero()
    assert cols.min() >= box.x and cols.max() < box.x2
    return rows.min(), rows.max()


@pytest.mark.parametrize("size", [(90, 60), (120, 90), (80, 200), (200, 50), (150, 150)])
@pytest.mark.parametrize("text", [
    "Hello", "Why are you going, Taguchi? My jumpy dog begs you, stay",
    "gypsy\njumpy\npuppy\ngyp"])
def test_text_stays_inside_its_box(size, text):
    # Regression: lines were measured shorter than they were drawn, so the last
    # one ran past the bottom edge.
    box = BBox(100, 100, *size)
    top, bottom = _drawn_rows(text, box)
    assert box.y <= top and bottom < box.y2
    assert abs((top - box.y) - (box.y2 - 1 - bottom)) <= 2   # centered


def test_text_too_long_for_the_smallest_size_is_still_wrapped():
    resolver = FontResolver()
    result = layout_text("far too many words for such a small box " * 3,
                         BBox(0, 0, 80, 20), Orientation.HORIZONTAL, resolver)
    assert result.font_size == DEFAULT_SIZE_RANGE[0]
    font = resolver.get(result.font_size)
    assert len(result.lines) > 1
    assert all(font.getbbox(line)[2] <= 80 for line in result.lines)
