# `image_translator/typeset/`

## Overview

The `TypesetEngine` and its style-analysis, font and layout helpers
(`PLAN.md` "High-fidelity typesetting"). Logic-based (PIL/numpy), no model
weights. Runs after restoration: it draws each translation onto the restored
(text-erased) page.

## `fonts.py`

Finds a font that can render the target language. No fonts ship with the
app (`docs/DECISIONS.md` D8). Lookup order:
1. A font in `resources/fonts/` that covers the language.
2. A preferred installed font, searched in the usual font folders.
3. For Chinese and Japanese: any installed font that covers it.

- `FONTS_DIR` — `resources/fonts/` (optional, user-supplied fonts).
- `COVERAGE_SAMPLES` — the characters a font must draw to be *chosen*:
  `"en": "Agōū"` (macron vowels of romanized names), `"zh": "中文们这说"`
  (includes simplified-only forms), `"ja": "日本語あア"`. Japanese is not a
  target language: the window uses it to show the source text (`ui/fonts.py`).
- `REQUIRED_SAMPLES` — what a font must draw for the language to be readable
  at all (used by the missing-font notice): `"en": "Ag"`, `"zh"` as above.
  Pillow's built-in font meets the English one.
- `PREFERRED_FONTS` — lower-case file names, best first.
  - zh: `msyh.ttc` (Microsoft YaHei), Noto Sans CJK SC, Source Han Sans,
    Noto Sans SC (incl. the variable `NotoSansSC-VF.ttf`), WenQuanYi,
    PingFang, Hiragino Sans GB, SimHei, DengXian, Droid Sans Fallback,
    SimSun.
  - ja: Meiryo, Yu Gothic, MS Gothic, Noto Sans CJK JP, Noto Sans JP, IPA,
    Takao, VL Gothic, Hiragino.
  - en: `segoeui.ttf`, `arial.ttf`, Noto Sans, DejaVu Sans, Liberation
    Sans, Ubuntu, Helvetica.
- `FontChoice(path, index=0)` — a font file plus its face index inside a
  collection (`.ttc`).
- `load_font(choice, size) -> FreeTypeFont` — loads the face; a variable font
  is switched to its Regular instance (Noto SC VF defaults to Thin). Raises
  `OSError` if the file isn't a font.
- `font_covers(font, text) -> bool` — True if every non-space character
  draws differently from the missing-glyph box. The box is the glyph drawn
  for U+10FFFD, a private-use code point that no font has.
- `system_font_dirs() -> list[Path]` — existing font folders:
  - Windows: `%WINDIR%\Fonts` and `%LOCALAPPDATA%\Microsoft\Windows\Fonts`;
  - Linux: `~/.local/share/fonts`, `~/.fonts`, `/usr/share/fonts`,
    `/usr/local/share/fonts`;
  - macOS: `/System/Library/Fonts`, `/Library/Fonts`, `~/Library/Fonts`;
  - WSL: `/mnt/c/Windows/Fonts`.
- `find_font(target_lang, *, search_dirs=None, bundled_dir=None) ->
  FontChoice | None` — the lookup:
  1. Any font in the bundled folder that covers the language.
  2. Preferred names found directly in each font folder. This is cheap on
     Windows, where every font sits in one folder.
  3. Preferred names matched case-insensitively through a recursive listing
     (Linux, e.g. `truetype/dejavu/DejaVuSans.ttf`).
  4. Chinese and Japanese: any installed font that covers the language (logs a
     warning if none does).

  English with no match returns None, so Pillow's built-in font is used. In
  a collection, the face whose family name contains " SC", "GB", "YaHei" or
  "Simplified" is preferred. Results, including None, are cached for the
  life of the process.
- `clear_font_cache()` — forget cached lookups (used by tests). Nothing in
  the app calls it, so a font installed while the app runs is only found
  after a restart.

## `font_analyzer.py`

- `StyleProfile` — `orientation`, `text_color`, `outline_color`,
  `has_outline`, `is_bold`.
- `contrast_color(rgb) -> rgb` — white for dark text, black for light text:
  the colour of the text's halo.
- `background_clashes(background, text_color) -> bool` — True if more than
  `CLASH_FRACTION` (8%) of the background's pixels are within
  `CLASH_LUMINANCE` (96) luminance of the text, i.e. art, screentone or a
  dark panel that would make the text hard to read. A plain bubble doesn't
  clash.
- `analyze_region(crop, orientation, background=None) -> StyleProfile` —
  estimates the ink colour from the dark/light pixel split of the source
  crop.
  - Given `background` (the restored crop): an outline only when the
    background clashes.
  - Without it: an outline when dark and light pixels coexist with 2–45%
    ink.
  - `outline_color` always contrasts with the text, so an outline is a
    readable halo and never a thicker stroke. Before 2026-12-15 it was black
    around black text, which made English look bold.

## `layout.py`

- `FontResolver(font_path=None, *, target_lang="en", index=0,
  search_dirs=None)`.
  - Attributes: `choice` (`FontChoice | None`; None means Pillow's built-in
    font) and `target_lang`.
  - `get(size)` — font at `size` px, cached. Falls back to the built-in font
    if the file can't be loaded.
  - `covers_target()` — True if the font draws `REQUIRED_SAMPLES[target_lang]`.
- `normalize_text(text) -> str` — Unicode spaces (no-break, en/em,
  ideographic `　`, tab) become plain spaces, zero-width characters are
  removed, runs of spaces collapse, and CR/LF become `\n`. Line breaks are
  kept; blank lines are dropped.
- `LayoutResult` — `lines`, `font_size`, `orientation`, `line_spacing`, and
  `line_step` (pixels from one line or column to the next).
- `ink_span(lines, font, line_step) -> (top, bottom)` — where the drawn ink
  starts and ends. Fitting and drawing both use it, so text that fits stays
  inside its box.
- `layout_text(text, bbox, orientation, resolver, *, size_range,
  min_margin)` — normalizes the text, then binary-searches the largest size
  that fits.
  - Horizontal: greedy word wrap per `\n` line, with a character wrap for
    CJK or long tokens. Text too long even at the smallest size is still
    wrapped, and may run past the box.
  - Vertical: CJK columns, right to left, with whitespace and newlines
    dropped.
- Constants `DEFAULT_SIZE_RANGE=(8,48)`, `MIN_MARGIN_PX=4`.

## `engine.py`

- `_target_orientation(target_lang)` — layout direction for the *translated*
  text: HORIZONTAL for EN and ZH (v1), whatever the source bubble's
  orientation.
- `estimate_char_limit(bbox, orientation, *, avg_char_px=16)` — soft
  per-bubble length hint for the translator.
- `halo_width(font_size) -> int` — outline width, `max(1, round(size/12))`.
- `TypesetEngine(resolver=None)` — `resolver` forces one font for every
  language (tests); otherwise each target language gets its own resolver.
  - `resolver_for(target_lang)` — that language's `FontResolver`, created
    once.
  - `missing_font_notice(target_lang) -> str | None` — a user-facing message
    ("No installed font can display Chinese text…") when no font covers the
    language, else None.
  - `render_page(restored, source, regions)` — for each region with text:
    1. Analyze the style from the source crop, with the restored crop as
       background.
    2. Lay out the text with the region's language resolver.
    3. Draw it, with a contrasting halo of `halo_width` only when the style
       has an outline.

    Skips empty text.
