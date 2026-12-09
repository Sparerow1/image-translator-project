# `image_translator/typeset/`

## Overview

The `TypesetEngine` and its `FontAnalyzer`/layout helpers (`PLAN.md`
"High-fidelity typesetting"). Logic-based (PIL/numpy), no model weights.

## `font_analyzer.py`

- `StyleProfile` — `orientation`, `text_color`, `outline_color`,
  `has_outline`, `is_bold`.
- `analyze_region(crop, orientation) -> StyleProfile` — estimates ink color
  and outline from the dark/light pixel split.

## `layout.py`

- `FontResolver(font_path=None)` — `get(size)`; prefers a bundled
  `resources/fonts/*.ttf|otf`, else Pillow's scalable default.
- `LayoutResult` — `lines`, `font_size`, `orientation`, `line_spacing`.
- `layout_text(text, bbox, orientation, resolver, *, size_range, min_margin)`
  — horizontal greedy wrap + binary-search size; vertical CJK columns.
- Constants `DEFAULT_SIZE_RANGE=(8,48)`, `MIN_MARGIN_PX=4`.

## `engine.py`

- `_target_orientation(target_lang)` — layout direction for the *translated*
  text: HORIZONTAL for EN/ZH (v1), independent of the source bubble's
  orientation, so English/Chinese isn't stacked vertically.
- `estimate_char_limit(bbox, orientation, *, avg_char_px=16)` — soft
  per-bubble length hint for the translator.
- `TypesetEngine(resolver=None).render_page(restored, source, regions)` —
  analyze source style, lay out each translation (target-language direction),
  draw onto the restored page (outline when detected). Skips empty text.
