"""Unit tests for target-language font lookup and the typeset halo.

Covers the two typesetting bugs found on 2026-12-15: Chinese rendered as
missing-glyph boxes (no CJK font was ever looked up) and English drawn too
thick (black text got a black outline).
"""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont

from image_translator.models.enums import Orientation
from image_translator.models.geometry import BBox
from image_translator.models.regions import (
    OCRResult,
    TextRegion,
    TranslatedRegion,
    TranslationResult,
)
from image_translator.typeset.engine import TypesetEngine, halo_width
from image_translator.typeset.font_analyzer import (
    analyze_region,
    background_clashes,
    contrast_color,
)
from image_translator.typeset.fonts import (
    COVERAGE_SAMPLES,
    FontChoice,
    find_font,
    font_covers,
    load_font,
)
from image_translator.typeset.layout import FontResolver, layout_text, normalize_text

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


def _black_bar_on_white(size=(60, 40)) -> Image.Image:
    """A crop that looks like dark lettering in a plain white bubble."""
    img = Image.new("RGB", size, WHITE)
    ImageDraw.Draw(img).rectangle((10, 15, 49, 24), fill=BLACK)
    return img


REGION_BOX = BBox(10, 10, 180, 60)


def _region(text: str, lang: str) -> TranslatedRegion:
    return TranslatedRegion(
        region=TextRegion(id=0, bbox=REGION_BOX, orientation=Orientation.HORIZONTAL),
        ocr=OCRResult(text="こんにちは"),
        translation=TranslationResult(text=text), target_lang=lang)


# --- glyph coverage -------------------------------------------------------
def test_default_font_covers_latin_but_not_chinese():
    font = ImageFont.load_default(size=24)
    assert font_covers(font, "Hello")
    assert not font_covers(font, "中文")


def test_font_covers_ignores_spaces(make_font, tmp_path):
    font = load_font(FontChoice(make_font(tmp_path / "t.ttf")), 24)
    assert font_covers(font, "中 文")


# --- find_font --------------------------------------------------------------
def test_find_font_zh_uses_a_bundled_cjk_font(font_dirs, make_font):
    _, bundled = font_dirs
    path = make_font(bundled / "mine.ttf")
    assert find_font("zh") == FontChoice(path, 0)


def test_find_font_zh_prefers_a_known_font_over_others(font_dirs, make_font):
    installed, _ = font_dirs
    make_font(installed / "aaa-other.ttf")
    preferred = make_font(installed / "simhei.ttf")
    assert find_font("zh") == FontChoice(preferred, 0)


def test_find_font_zh_finds_a_preferred_font_in_a_subfolder(font_dirs, make_font):
    installed, _ = font_dirs
    preferred = make_font(installed / "truetype" / "wqy" / "wqy-microhei.ttc")
    assert find_font("zh") == FontChoice(preferred, 0)


def test_find_font_zh_skips_a_preferred_font_without_cjk_glyphs(font_dirs, make_font):
    installed, _ = font_dirs
    make_font(installed / "simhei.ttf", chars="Ag")  # right name, Latin only
    fallback = make_font(installed / "zz-any.ttf")
    assert find_font("zh") == FontChoice(fallback, 0)


def test_find_font_zh_returns_none_without_a_cjk_font(font_dirs, make_font):
    installed, _ = font_dirs
    make_font(installed / "latin.ttf", chars="Ag")
    assert find_font("zh") is None


def test_find_font_ja_picks_the_japanese_face_of_a_collection(font_dirs, make_font):
    from fontTools.ttLib import TTCollection, TTFont

    bundled, installed = font_dirs
    chars = COVERAGE_SAMPLES["ja"]
    faces = [make_font(installed.parent / f"{lang}.ttf", chars, family=f"Noto CJK {lang}")
             for lang in ("KR", "SC", "JP")]
    collection = TTCollection()
    collection.fonts = [TTFont(face) for face in faces]
    path = installed / "notosanscjk-regular.ttc"
    path.parent.mkdir(parents=True, exist_ok=True)
    collection.save(str(path))
    assert find_font("ja", search_dirs=(installed,), bundled_dir=bundled) == FontChoice(path, 2)


def test_find_font_en_without_bundled_font_uses_pillow_default(font_dirs, make_font):
    installed, _ = font_dirs
    make_font(installed / "simhei.ttf")  # installed fonts aren't used for EN
    assert find_font("en") is None


def test_find_font_ignores_files_that_are_not_fonts(font_dirs, make_font):
    installed, _ = font_dirs
    (installed / "broken.ttf").write_bytes(b"not a font")
    good = make_font(installed / "zz-good.ttf")
    assert find_font("zh") == FontChoice(good, 0)


def test_find_font_en_prefers_an_installed_font_with_macron_letters(font_dirs,
                                                                    make_font):
    installed, _ = font_dirs
    arial = make_font(installed / "arial.ttf", chars="Agōū")
    assert find_font("en") == FontChoice(arial, 0)


def test_find_font_en_finds_a_linux_font_in_a_subfolder(font_dirs, make_font):
    """Regression: EN only looked at the top of each font folder."""
    installed, _ = font_dirs
    dejavu = make_font(installed / "truetype" / "dejavu" / "DejaVuSans.ttf",
                       chars="Agōū")
    assert find_font("en") == FontChoice(dejavu, 0)


def test_find_font_en_skips_an_installed_font_without_macron_letters(font_dirs,
                                                                     make_font):
    installed, _ = font_dirs
    make_font(installed / "arial.ttf", chars="Ag")  # would draw "ō" as a box
    assert find_font("en") is None


# --- FontResolver ----------------------------------------------------------
def test_resolver_for_zh_covers_chinese_when_a_font_is_installed(font_dirs, make_font):
    installed, _ = font_dirs
    make_font(installed / "simhei.ttf")
    assert FontResolver(target_lang="zh").covers_target()


def test_resolver_for_zh_without_cjk_font_does_not_cover_chinese():
    assert not FontResolver(target_lang="zh").covers_target()


def test_resolver_for_en_covers_latin_with_default_font():
    assert FontResolver(target_lang="en").covers_target()


def test_resolver_with_explicit_path_uses_that_font(make_font, tmp_path):
    path = make_font(tmp_path / "x.ttf")
    resolver = FontResolver(path, target_lang="zh")
    assert resolver.choice == FontChoice(path, 0)
    assert resolver.covers_target()


# --- TypesetEngine fonts (regression: ZH drawn as boxes) -------------------
def test_engine_uses_a_cjk_font_for_chinese_regions(font_dirs, make_font):
    installed, _ = font_dirs
    path = make_font(installed / "simhei.ttf")
    engine = TypesetEngine()
    assert engine.resolver_for("zh").choice == FontChoice(path, 0)
    assert engine.resolver_for("en").choice is None
    assert engine.missing_font_notice("zh") is None


def test_engine_reports_missing_chinese_font():
    notice = TypesetEngine().missing_font_notice("zh")
    assert notice and "Chinese" in notice and "font" in notice


def test_engine_draws_chinese_glyphs_not_boxes(font_dirs, make_font):
    installed, _ = font_dirs
    make_font(installed / "simhei.ttf")
    page = Image.new("RGB", (200, 80), WHITE)
    with_font = TypesetEngine().render_page(page, page, [_region("中文", "zh")])
    boxes = TypesetEngine(FontResolver(target_lang="en")).render_page(
        page, page, [_region("中文", "zh")])
    # The test font draws solid bars; the default font draws outlined boxes.
    assert with_font.tobytes() != boxes.tobytes()
    assert with_font.convert("L").getextrema()[0] < 255  # something was drawn


# --- outline / halo (regression: EN drawn too thick) ------------------------
def test_contrast_color_is_opposite_of_text():
    assert contrast_color(BLACK) == WHITE
    assert contrast_color((20, 20, 30)) == WHITE
    assert contrast_color(WHITE) == BLACK


def test_plain_bubble_background_needs_no_outline():
    profile = analyze_region(_black_bar_on_white(), Orientation.HORIZONTAL,
                             background=Image.new("RGB", (60, 40), WHITE))
    assert not profile.has_outline
    assert profile.outline_color is None


def test_busy_background_gets_a_contrasting_halo():
    busy = Image.new("RGB", (60, 40), WHITE)
    ImageDraw.Draw(busy).rectangle((0, 0, 59, 19), fill=(40, 40, 40))  # dark art
    profile = analyze_region(_black_bar_on_white(), Orientation.HORIZONTAL,
                             background=busy)
    assert profile.has_outline
    assert profile.outline_color == WHITE


def test_light_text_on_light_art_gets_a_dark_halo():
    crop = Image.new("RGB", (60, 40), BLACK)
    ImageDraw.Draw(crop).rectangle((10, 15, 49, 24), fill=WHITE)
    profile = analyze_region(crop, Orientation.HORIZONTAL,
                             background=Image.new("RGB", (60, 40), (230, 230, 230)))
    assert profile.has_outline
    assert profile.outline_color == BLACK


def test_inferred_outline_without_background_contrasts_with_text():
    # Old behavior drew black text with a black outline (just thicker text).
    profile = analyze_region(_black_bar_on_white(), Orientation.HORIZONTAL)
    assert profile.has_outline  # dark and light pixels with 17% ink
    assert profile.outline_color == WHITE


def test_background_clashes_ignores_a_few_stray_pixels():
    bg = Image.new("RGB", (100, 100), WHITE)
    ImageDraw.Draw(bg).line((0, 0, 99, 0), fill=BLACK)  # 1% bubble border
    assert not background_clashes(bg, BLACK)


def test_halo_width_scales_with_font_size():
    assert halo_width(8) == 1
    assert halo_width(24) == 2
    assert halo_width(48) == 4


def test_english_on_plain_bubble_is_drawn_without_a_stroke():
    """Regression: plain-bubble English used to get a 2px black stroke."""
    source = Image.new("RGB", (200, 80), WHITE)
    ImageDraw.Draw(source).rectangle((30, 30, 150, 40), fill=BLACK)  # original ink
    restored = Image.new("RGB", (200, 80), WHITE)
    engine = TypesetEngine()
    out = engine.render_page(restored, source, [_region("Hello there", "en")])

    # Draw the same layout with no stroke at all; the output must match it.
    region = _region("Hello there", "en")
    resolver = engine.resolver_for("en")
    layout = layout_text("Hello there", region.region.bbox, Orientation.HORIZONTAL,
                         resolver)
    expected = restored.copy()
    style = analyze_region(source.crop(region.region.bbox.to_int_tuple()),
                           Orientation.HORIZONTAL)
    engine._draw_horizontal(ImageDraw.Draw(expected), layout, region.region.bbox,
                            resolver.get(layout.font_size), style, 0, None)
    assert out.tobytes() == expected.tobytes()


# --- text normalization (regression: unicode spaces drawn as boxes) ---------
def test_normalize_text_turns_unicode_spaces_into_plain_spaces():
    assert normalize_text("Yutaka\u3000Head\u00a0Coach") == "Yutaka Head Coach"


def test_normalize_text_drops_zero_width_characters_and_extra_spaces():
    assert normalize_text("Okayama\u200b  Tina\ufeff FSC ") == "Okayama Tina FSC"


def test_normalize_text_keeps_line_breaks_and_drops_blank_lines():
    assert normalize_text("Yutaka\r\n\nHead Coach\n") == "Yutaka\nHead Coach"


def test_line_break_in_translation_starts_a_new_layout_line():
    resolver = FontResolver(target_lang="en")
    layout = layout_text("Yutaka Fukurogi\nHead Coach", BBox(0, 0, 400, 200),
                         Orientation.HORIZONTAL, resolver)
    assert layout.lines == ("Yutaka Fukurogi", "Head Coach")
    assert all("\n" not in line for line in layout.lines)


def test_vertical_layout_ignores_line_breaks():
    layout = layout_text("一二\n三四", BBox(0, 0, 80, 200), Orientation.VERTICAL,
                         FontResolver(target_lang="zh"))
    assert "".join(layout.lines) == "一二三四"
