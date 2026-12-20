# `training/detection/`

## Overview

Data tools for the project's own text detector (D9, D10). The detector will
output text-block **boxes** plus a pixel **mask** of the letters, so it can
replace CTD's `detect_with_mask`. This package makes its training and test
data from the local Manga109 v2026 release. Nothing here ships with the app:
`pyproject.toml` packages `image_translator*` only, and the extra
`train-data` (fonttools, PySide6) is needed only for these tools.

Flow: `manga109` (read) → `splits` (books per split) → `pages` (cut spreads)
→ `automask` (letter masks) → `export` (files on disk); then `synthetic`
(drawn-on text, fonts from `fonts`) and `testset` + `review_tool` (the
hand-checked test set). `__main__` is the command line. Feature overview:
`docs/features/detector-training-data.md`.

Mask values everywhere: `TEXT` = 255, `BACKGROUND` = 0, `IGNORE` = 128
(the mask loss must skip `IGNORE` pixels).

## `manga109.py`

- `Box(x0, y0, x1, y1)`: frozen; `x1`/`y1` exclusive. `width`, `height`,
  `area`, `as_list()`.
- `TextBox(box, text)`; `SpreadAnnotation(book, index, width, height,
  image_path, texts)`: one Manga109 image.
- `read_books(root) -> list[str]`: titles from `books.txt`. Raises
  `Manga109Error` if the file is missing.
- `read_book(root, book) -> list[SpreadAnnotation]`: parses
  `annotations/<book>.xml` `<text>` elements only (dialogue; COO is not
  read). Boxes are clipped to the image; empty ones are dropped. Raises
  `Manga109Error` on a missing or broken file.
- `iter_spreads(root, books=None)`: yields every image of the books.

## `splits.py`

- `Splits(train, val, test, seed)`: `split_of(book)` (raises `KeyError`),
  `save(path)`, `Splits.load(path)`.
- `make_splits(books, *, val_count=11, test_count=11, seed=109) -> Splits`:
  shuffles the sorted titles with the seed, so the result does not depend on
  input order. Raises `ValueError` when train would be empty.

## `pages.py`

- `PageCut(side, x_offset, width, height, texts, ignore)`: one page; box
  coordinates are page-relative.
- `cut_spread(spread, *, min_keep_fraction=0.3) -> list[PageCut]`:
  - a landscape image becomes the right page `"R"` (`[mid, w)`, read first)
    and the left page `"L"` (`[0, mid)`);
  - a portrait image stays whole (`"F"`);
  - a box crossing the cut is kept on each side holding ≥ 30% of its area;
    a smaller sliver becomes an `ignore` region on that side.

## `automask.py`

- `AutoMaskConfig`: `pad_px=10`, `outside_px=6`, `paper_min_mean=215`,
  `paper_max_std=25`, `min_ink_fraction=0.02`, `max_ink_fraction=0.6`,
  `max_shape_fraction=0.5`, `tiny_px=12`, `max_dots=40`,
  `max_dropped_fraction=0.08`, `ring_px=2`, `min_box_px=64`.
- `MaskStatus.PASS` / `FAIL`; `BoxMask(region, mask, status, reason,
  inverted)`: the mask covers `region` (the box grown by `pad_px`).
- `box_mask(gray, box, config=None) -> BoxMask`:
  1. Otsu threshold on the box pixels, trying dark-on-light first, then
     light-on-dark (`inverted=True`).
  2. Shapes are dropped if they reach `outside_px` beyond the box (bubble
     borders, art) or cover over half the box. Letters that only touch the
     box edge are kept.
  3. Quality check. The paper is measured after removing every dark shape
     plus a `ring_px` ring around it (anti-aliased edges). The check fails
     when the paper is not bright (or dark), when it is uneven, when the ink
     share is out of range, when there are more than `max_dots` tiny dots
     (screentone), or when dropped shapes cover more than
     `max_dropped_fraction` of the box (art behind text).

  On `FAIL` the mask still holds the best guess (a draft).
- `page_mask(gray, boxes, ignore=None, config=None, *, keep_failed=False)
  -> (mask, results)`: the full-page training mask.
  - Outside boxes is `BACKGROUND`. Passing boxes write `TEXT`; failing boxes
    and `ignore` regions write `IGNORE`.
  - `keep_failed=True` writes failing drafts as `TEXT` instead (used for
    test-set drafts).
  - Precedence: `TEXT` > `IGNORE` > `BACKGROUND`.

## `export.py`

- `PageRecord`: one line of `labels.jsonl`. Fields: `id`, `image`, `mask`
  (relative to the split folder), `source` (`manga109`/`synthetic`),
  `width`, `height`, `boxes`, `texts`, `box_status` (aligned with `boxes`),
  `book`, `index`, `side`. Has `to_json()` / `from_json()`.
- `page_id(book, index, side)` → `<book>__<index:03d>_<side>`.
- `read_gray(path)` / `write_image(path, image)`: grayscale IO. JPEG is
  written at quality 95, other formats lossless. Both raise `ExportError`.
- `export_page(...)`, `export_book(root, book, split_dir, config=None)`:
  write one page / every page of a book. Annotated pages without an image
  file are skipped; this is logged as a warning only if the page has text.
- `export_manga109(root, out, *, splits=None, books=None, workers=1) -> dict`:
  - writes `splits.json`, then `manga109/<split>/{images,masks,labels.jsonl}`
    and `manga109/summary.json` (pages, boxes, pass rate per split);
  - reuses `out/splits.json` when present;
  - a partial export (`books=`) **merges** into an existing `labels.jsonl`;
  - `workers > 1` uses a process pool, one book per task.
- `read_labels(path) -> list[PageRecord]`.

## `fonts.py`

- `FONT_SOURCES`: 13 OFL fonts from Google Fonts `ofl/`, covering gothic,
  mincho, rounded, display and five handwriting styles.
- `download_fonts(font_dir=~/.cache/image-translator-training/fonts,
  sources=FONT_SOURCES, *, timeout=60) -> list[Path]`:
  - downloads only the fonts that are missing;
  - checks that each file opens as a font and deletes it if not;
  - raises `FontDownloadError` on a network error or a bad file.
- `find_fonts(font_dir) -> list[Path]`.

## `synthetic.py`

- `SyntheticConfig`: blocks per page, font size, characters per line, lines,
  `vertical_prob=0.8`, `style_weights` (`plain`, `outlined`, `inverted`,
  `hollow`), `bubble_prob`, `furigana_prob`, rotation, blur, JPEG quality,
  `placement_tries`, `margin_px`, `min_contrast=80`.
- `font_charset(path)` (cached), `usable_text(text, charset)`,
  `wrap(text, per_line, max_lines)`.
- `render_block(lines, font_path, font_px, *, vertical, style, rng,
  furigana_prob=0, rotation=0) -> RenderedBlock`:
  - vertical text uses raqm `ttb`, with columns right to left;
  - `fill` / `stroke` coverage maps are cropped tightly to the drawn text.

  Raises `ValueError` for an unknown style or when nothing was drawn.
- `composite(gray, mask, block, x, y) -> Box`: draws the outline, then the
  letters, and marks `stroke > 0.5` as `TEXT`.
- `is_visible(background, block, config)`: the block's outer colour must
  differ from the mean background under it by `min_contrast`. This keeps
  invisible text out of the labels. Known limit: the `outlined` style
  (white outline) is only placed on darker areas.
- `draw_bubble`, `find_free_spot(occupied, size, rng, tries)`, `degrade`
  (blur + JPEG round trip).
- `make_synthetic_page(base, base_dir, corpus, fonts, rng, config) ->
  (gray, mask, new_boxes, new_texts)`: keeps the page's real labels and adds
  blocks only where the page has no labels.
- `make_synthetic_set(export_dir, out, count, fonts, *, split="train",
  seed=0, config=None) -> int` (blocks drawn):
  - writes `out/synthetic/<split>/` with records `syn_<n>`;
  - text comes from the same split's transcriptions;
  - page `n` uses seed `seed * 1_000_003 + n`, so the set is reproducible.

## `testset.py`

- `ReviewStatus`:
  - `draft`: not checked yet;
  - `checked`: first pass done; flagged boxes were redone or accepted;
  - `approved`: the user did the final check.

  The values are stored in `review.json`, so they are stable.
- `BoxFix`:
  - `accept`;
  - `invert` (light letters on dark);
  - `local` (adaptive threshold);
  - `tone` (remove screentone dots, see `remove_tone`);
  - `manual` (keeps the flag, for the brush).
- `PageReview(status, flagged, notes)`; `TestSet(root, records, reviews)`
  with `record`, `mask_path`, `image_path`, `save()` (atomic write of
  `review.json`), `load(root)`, `counts()` and
  `reopen(page_id, flagged, note="")`. `reopen` sends a page back to
  `checked` with the given boxes framed and a note, so it stops counting
  until approved again. It raises `KeyError` for an unknown page and
  `IndexError` for a bad box index, before changing anything. It also turns
  a `draft` page into `checked`. The caller saves.
- `select_pages(records, count=200, seed=0)`: books take turns; pages
  without text are skipped.
- `build_test_set(export_dir, out=None, *, count=200, seed=0, config=None)
  -> TestSet`:
  - reads only the **test** split and writes `images/`, `masks/`
    (editable), `drafts/` (originals) and `review.json`;
  - every box gets a draft (`keep_failed=True`), and failing boxes are
    flagged;
  - gutter slivers stay `IGNORE`, except where a kept box's letters reach
    into them;
  - raises `FileExistsError` if a test set already exists, so checked work
    is never overwritten.
- `local_threshold_mask(gray, box, config=None)`: adaptive threshold inside
  the box; big shapes touching the box edge are dropped.
- `remove_tone(gray, mask, box, other_boxes=None, config=None) -> mask`:
  removes screentone dots that a mask marked as letters, near one box.
  - Letters on tone keep a solid white halo; tone dots are split only by
    thin white gaps. The paper (Otsu-bright pixels) is "opened" with a
    `TONE_OPEN_PX` (3) square, which closes those gaps.
  - A shape smaller than `config.tiny_px` (12 px) is kept only if at
    least `TONE_MIN_PAPER` (60%) of a `TONE_RING_PX` (2 px) ring around it
    is that solid paper, as for an ellipsis dot or furigana in the halo.
  - Bigger shapes always stay. An earlier rule that removed thick "blobs"
    deleted bold kanji on real pages and was dropped. Clumps of dots, dots
    touching letters, and filled areas of the drawing are left for the
    user.
  - It only clears pixels, only in the box plus `config.pad_px`, and never
    inside `other_boxes`. `IGNORE` pixels are not touched.
- `apply_box_fix(test_set, page_id, box_index, fix, config=None)`:
  - `invert` / `local` first remove this box's own draft letters (including
    those sticking out of the box), then add the redo;
  - `tone` runs `remove_tone` on the saved mask (the page's other boxes are
    protected);
  - updates the flags, and a page with no flags left becomes `checked`;
  - the caller saves.

## `review_tool.py`

- `MaskCanvas(QGraphicsView)`:
  - shows the page, the mask overlay (text red, ignore yellow) and orange
    frames around flagged boxes;
  - left-drag paints `TEXT` (or erases when `erase_mode` is on), right-drag
    always erases, the wheel zooms and
    middle-drag pans;
  - has an undo stack (30 strokes), `paint_line`, `toggle_mask` and
    `undo`.
- `ReviewWindow(QMainWindow)`:
  - keys: `P`/`N` previous/next in order (saves edits first), `A` approve,
    `U` next page to check, `E` eraser toggle (`eraser_action`,
    `set_erase_mode(on)`; kept across pages), `M` mask on/off, `[`/`]` brush size (1–60),
    Ctrl+Z, Ctrl+S;
  - `next_pending()` returns the index of the next page after the current
    one that isn't approved (wrapping), or `None`. `go_to_next_pending()`
    shows it, or stays put if there is none;
  - `approve()` jumps to the next page to check. If none is left, it reloads
    the current page so the old frames clear;
  - known limit: `save()` writes the window's whole `review.json`, so a
    window opened earlier can overwrite changes made since;
  - opens at the first page that isn't approved and saves on close;
  - approving clears the page's flags and writes its mask.
- `gray_to_qimage`, `mask_to_overlay`, `run(root)`.

## `__main__.py`

`python -m training.detection <command>`, where `--out` defaults to
`~/datasets/manga109-detector`. Commands:

- `export --manga109 DIR [--workers N] [--books ...]`
- `fonts [--font-dir]`
- `synthetic [--count 20000] [--split train] [--seed 0]`: exits with 1 if
  no fonts are found
- `testset [--count 200] [--seed 0]`
- `review`: opens the tool on `<out>/testset`
