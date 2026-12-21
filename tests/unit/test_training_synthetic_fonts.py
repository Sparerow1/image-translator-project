"""Unit tests: synthetic text blocks and the font downloader (D10)."""

from __future__ import annotations

import random
import urllib.error

import numpy as np
import pytest

from training.detection.dataset.automask import BACKGROUND, TEXT
from training.detection.synthetic import fonts as fonts_module
from training.detection.synthetic.fonts import (
    FontDownloadError,
    FontSource,
    download_fonts,
    find_fonts,
)
from training.detection.synthetic.generate import (
    STYLES,
    RenderedBlock,
    SyntheticConfig,
    composite,
    find_free_spot,
    font_charset,
    is_visible,
    render_block,
    usable_text,
    wrap,
)

CHARS = "あいうえおかきくけこテスト"


@pytest.fixture
def font(tmp_path, make_font):
    return make_font(tmp_path / "f" / "Test.ttf", CHARS)


def test_font_charset_lists_drawable_characters(font):
    assert set(CHARS) <= font_charset(font)
    assert "漢" not in font_charset(font)


def test_usable_text_drops_spaces_and_unknown_characters(font):
    assert usable_text("あ い漢う\n", font_charset(font)) == "あいう"


def test_wrap_cuts_into_lines_and_caps_their_number():
    assert wrap("あいうえおか", 4, 5) == ["あいうえ", "おか"]
    assert wrap("あいうえおか", 2, 2) == ["あい", "うえ"]


@pytest.mark.parametrize("vertical", [True, False])
@pytest.mark.parametrize("style", STYLES)
def test_render_block_draws_something_inside_its_crop(font, vertical, style):
    block = render_block(["あいう", "えお"], font, 24, vertical=vertical, style=style,
                         rng=random.Random(0))
    assert block.fill.shape == block.stroke.shape
    assert (block.stroke > 0.5).any()
    # cropped tightly: every edge row/column has some coverage
    covered = block.stroke > 0.02
    assert covered[0].any() and covered[-1].any()
    assert covered[:, 0].any() and covered[:, -1].any()
    assert block.text == "あいうえお"


def test_vertical_block_is_taller_than_wide(font):
    block = render_block(["あいうえお"], font, 24, vertical=True, style="plain",
                         rng=random.Random(0))
    assert block.stroke.shape[0] > block.stroke.shape[1]


def test_outline_styles_cover_more_than_the_letters(font):
    block = render_block(["あいう"], font, 32, vertical=True, style="outlined",
                         rng=random.Random(0))
    assert (block.stroke > 0.5).sum() > (block.fill > 0.5).sum()


def test_render_block_rejects_unknown_style(font):
    with pytest.raises(ValueError):
        render_block(["あ"], font, 20, vertical=True, style="neon", rng=random.Random(0))


def _block(value=0, size=(10, 6)):
    stroke = np.zeros(size, np.float32)
    stroke[2:8, 1:5] = 1.0
    return RenderedBlock(stroke.copy(), stroke, value, value, "あ")


def test_composite_draws_block_and_marks_exact_mask():
    gray = np.full((50, 40), 250, np.uint8)
    mask = np.zeros_like(gray)
    box = composite(gray, mask, _block(), x=5, y=7)
    assert (box.x0, box.y0, box.x1, box.y1) == (5, 7, 11, 17)
    assert (gray[9:15, 6:10] == 0).all()
    assert (mask[9:15, 6:10] == TEXT).all()
    assert (mask == TEXT).sum() == 24
    assert (mask[gray == 250] == BACKGROUND).all()


def test_is_visible_needs_contrast_with_the_background():
    config = SyntheticConfig()
    assert is_visible(np.full((10, 6), 250, np.uint8), _block(0), config)
    assert not is_visible(np.full((10, 6), 20, np.uint8), _block(0), config)
    assert is_visible(np.full((10, 6), 20, np.uint8), _block(255), config)


def test_find_free_spot_avoids_occupied_pixels():
    occupied = np.zeros((100, 100), bool)
    occupied[:, :60] = True
    rng = random.Random(0)
    for _ in range(20):
        x, y = find_free_spot(occupied, (10, 10), rng, tries=200)
        assert x >= 60 and not occupied[y:y + 10, x:x + 10].any()


def test_find_free_spot_gives_up_when_nothing_fits():
    occupied = np.zeros((20, 20), bool)
    assert find_free_spot(occupied, (30, 5), random.Random(0), tries=5) is None
    occupied[:] = True
    assert find_free_spot(occupied, (5, 5), random.Random(0), tries=5) is None


# --- fonts ----------------------------------------------------------------

class _Response:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def read(self) -> bytes:
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None


SOURCES = (FontSource("A.ttf", "a/A.ttf", "gothic"),)


def test_download_fonts_saves_valid_fonts(tmp_path, make_font, monkeypatch):
    data = make_font(tmp_path / "src.ttf", CHARS).read_bytes()
    monkeypatch.setattr(fonts_module.urllib.request, "urlopen",
                        lambda url, timeout: _Response(data))
    paths = download_fonts(tmp_path / "fonts", SOURCES)
    assert paths == [tmp_path / "fonts" / "A.ttf"]
    assert find_fonts(tmp_path / "fonts") == paths


def test_download_fonts_skips_fonts_already_present(tmp_path, make_font, monkeypatch):
    make_font(tmp_path / "fonts" / "A.ttf", CHARS)

    def _no_network(url, timeout):
        raise AssertionError("should not download")

    monkeypatch.setattr(fonts_module.urllib.request, "urlopen", _no_network)
    assert download_fonts(tmp_path / "fonts", SOURCES) == [tmp_path / "fonts" / "A.ttf"]


def test_download_fonts_rejects_non_font_data(tmp_path, monkeypatch):
    monkeypatch.setattr(fonts_module.urllib.request, "urlopen",
                        lambda url, timeout: _Response(b"<html>not a font</html>"))
    with pytest.raises(FontDownloadError):
        download_fonts(tmp_path / "fonts", SOURCES)
    assert find_fonts(tmp_path / "fonts") == []


def test_download_fonts_maps_network_errors(tmp_path, monkeypatch):
    def _fail(url, timeout):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(fonts_module.urllib.request, "urlopen", _fail)
    with pytest.raises(FontDownloadError):
        download_fonts(tmp_path / "fonts", SOURCES)
    assert not list((tmp_path / "fonts").iterdir())


def test_font_sources_are_all_open_licence_google_fonts():
    for source in fonts_module.FONT_SOURCES:
        assert source.url.startswith("https://raw.githubusercontent.com/google/fonts/main/ofl/")
