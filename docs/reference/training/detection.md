# `training/detection/`

## Overview

Data and training tools for the project's own text detector (D9, D10). The detector will
output text-block **boxes** plus a pixel **mask** of the letters, so it can
replace CTD's `detect_with_mask`. This package makes its training and test
data from the local Manga109 v2026 release. Nothing here ships with the app:
`pyproject.toml` packages `image_translator*` only, and the extra
`train-data` (fonttools, PySide6) is needed only for these tools.

Flow: `manga109` (read) → `splits` (books per split) → `pages` (cut spreads)
→ `automask` (letter masks) → `export` (files on disk); then `synthetic`
(drawn-on text, fonts from `fonts`) and `testset` + `review_tool` (the
hand-checked test set). Training: `model` (network) + `losses` (targets,
losses) + `data` (training crops) → `train` (loop, checkpoints) →
`evaluate` (scores) and `inference` (one page) → `onnx_export` (file for
`cv2.dnn`). Fine-tuning for missed text (det-v2): `hints` (ignore regions
and hard pages from a checkpoint, sound effects from `sfx`) feeds `data`,
`synthetic` and `train`. `__main__` is the command line; the extra `train` (torch,
torchvision, onnx<1.18) is needed for training. Feature overviews:
`docs/features/detector-training-data.md`,
`docs/features/detector-training.md`.

Layout (since 2026-12-21; module names in the flow above are short forms):

| Folder | Modules |
|--------|---------|
| `dataset/` | `manga109`, `splits`, `pages`, `automask`, `export`, `sfx` |
| `synthetic/` | `fonts`, `generate`, `handwriting` (the synthetic page maker) |
| `testset/` | `core` (test-set logic), `review_tool` |
| `model/` | `network` (the detector), `losses`, `inference`, `onnx_export` |
| `train/` | `loop` (training loop, checkpoints), `data`, `hints` |
| `evaluate/` | `scores`, `erase_check`, `validation` (picks the round), `pool` |

Import by full path, e.g. `from training.detection.model.network import
…`. The command line (`python -m training.detection …`) did not change, and
checkpoints hold plain dicts, so runs saved before the move still load.

Mask values everywhere: `TEXT` = 255, `BACKGROUND` = 0, `IGNORE` = 128
(the mask loss must skip `IGNORE` pixels).

## `dataset/manga109.py`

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

## `dataset/splits.py`

- `Splits(train, val, test, seed)`: `split_of(book)` (raises `KeyError`),
  `save(path)`, `Splits.load(path)`.
- `make_splits(books, *, val_count=11, test_count=11, seed=109) -> Splits`:
  shuffles the sorted titles with the seed, so the result does not depend on
  input order. Raises `ValueError` when train would be empty.

## `dataset/pages.py`

- `PageCut(side, x_offset, width, height, texts, ignore)`: one page; box
  coordinates are page-relative.
- `cut_spread(spread, *, min_keep_fraction=0.3) -> list[PageCut]`:
  - a landscape image becomes the right page `"R"` (`[mid, w)`, read first)
    and the left page `"L"` (`[0, mid)`);
  - a portrait image stays whole (`"F"`);
  - a box crossing the cut is kept on each side holding ≥ 30% of its area;
    a smaller sliver becomes an `ignore` region on that side.

## `dataset/automask.py`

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
- `polarity_letters(gray, box, inverted, config=None) -> (region, kept)`:
  the letter shapes of one polarity (dark, or light with `inverted=True`)
  by the same threshold and shape sorting as `box_mask`, with no quality
  check and no automatic polarity choice. `region` is the box grown by
  `pad_px`; `kept` a bool mask over it (empty for boxes under
  `min_box_px`). Used by the review tool's fills.

## `dataset/export.py`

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

## `synthetic/fonts.py`

- `FONT_SOURCES`: 15 OFL fonts from Google Fonts `ofl/`, covering gothic,
  mincho, rounded, display, five handwriting styles and two `decorated`
  (outlined/layered: Rampart One, Train One).
- `FONT_STYLES` (file name → style) and `font_style(path) -> str`
  (`"other"` for unknown files).
- `download_fonts(font_dir=~/.cache/image-translator-training/fonts,
  sources=FONT_SOURCES, *, timeout=60) -> list[Path]`:
  - downloads only the fonts that are missing;
  - checks that each file opens as a font and deletes it if not;
  - raises `FontDownloadError` on a network error or a bad file.
- `find_fonts(font_dir) -> list[Path]`.

## `dataset/ends.py`

- `without_unlabelled_ends(records, ends=END_PAGES) -> list[PageRecord]`:
  drops pages without any box among the first and last `ends` (4) double pages
  of each book. Used by `training_records` and `make_synthetic_set` when
  `skip_unlabelled_ends` is set (off by default).

## `synthetic/paper.py`

- `blank_page(shape, rng) -> (page, margin)`: plain white, grey, dotted or
  dark paper, 30 % with a frame; text belongs inside `margin`.

## `synthetic/recipes.py`

- `RECIPES`: named `SyntheticConfig`s; `det-v4` is the only one.

## `synthetic/title_styles.py`

The layers of det-v4 title letters (no drawing of text itself).

- `TitleLook`: widths and greys of one block: `outer_px`, `outer_value`,
  `fill` (two greys), `sharp`, `inner_px`, `inner_value`, `shadow` `(dx, dy)`;
  `reach_px` is how far anything is drawn from the letter.
- `choose_look(style, font_px, rng, dark_outside=None) -> TitleLook`: random
  look; neighbouring layers and the halves of `split` differ by at least 60
  grey levels. `ValueError` for another style.
- `cast_shadow(layer, shift) -> ndarray`: smears a coverage map along a
  45-degree shift into a solid shadow; `ValueError` for another angle.
- `ramp(length, start, end, fill, sharp) -> ndarray`: greys along a line,
  fading or switching in the middle.

## `synthetic/generate.py` (was `synthetic.py`)

- `SyntheticConfig`: blocks per page, font size, characters per line, lines,
  `vertical_prob=0.8`, `style_weights` (`plain`, `outlined`, `inverted`,
  `hollow`), `bubble_prob`, `furigana_prob`, rotation, blur, JPEG quality,
  `placement_tries`, `margin_px`, `min_contrast=80`; det-v2 options (all
  off by default): `font_style_weights` (`(style, weight)` pairs, unlisted
  styles weigh 1), `big_text_prob` with `big_font_px=(72, 160)` and
  `big_chars=(2, 6)` (one short line of large letters).
  det-v3 options (also off by default; old settings give byte-identical
  pages): `style_weights` may be shorter or longer than four and weights
  the first `len()` of `STYLES` (`plain`, `outlined`, `inverted`,
  `hollow`, `screentone`, `crosshatch`, `panel`, then the four title styles;
  more weights than styles
  → `ValueError`); `shout_prob` (big slanted shouts, `shout_font_px=(56,
  140)`, `shout_chars=(2, 5)`, `shout_rotation_deg=20`, handwriting/display
  fonts, an ending from `SHOUT_ENDINGS`, and with `shout_mark_prob=0.4` a
  loose mark from `LOOSE_MARKS` beside it); `title_prob` (a heading line,
  `title_font_px=(36, 96)`, `title_chars=(2, 8)`, `title_vertical_prob=0.3`,
  decorated/display/mincho/gothic fonts, furigana above with
  `title_furigana_prob=0.5`, a frame with `title_frame_prob=0.4`).
  det-v4 options (also off by default, older settings unchanged):
  `lettering_prob` and `side_text_prob`, chances **per page**, with their
  `lettering_*` and `side_*` sizes, lines, spacing, fonts and styles;
  `fit_tries=8`, `spot_tries=6`, `min_visible_share=0.95`,
  `min_letter_visible=0.75` (see `is_readable`); `note_prob` (per page) with
  `notes=(1, 4)` and the `note_*` sizes, lengths and chances
  (`note_max_busy=0.08`: most drawn lines under a note).
- Styles: `screentone`/`crosshatch` (`PATTERN_STYLES`) draw a thin dark
  outline and fill the letters with a dot or 45° line pattern
  (`fill_pattern(style, shape, rng)`, `RenderedBlock.pattern`); letters
  smaller than `MIN_PATTERN_PX=32` are drawn hollow instead. `panel` draws
  light letters (225–255) on a dark panel (`draw_panel`): only the letters
  are `TEXT`, the panel stays background.
- Title styles (`TITLE_STYLES`: `double_rim`, `split`, `gradient`, `shadow`,
  det-v4): drawn by `_title_block` from a `TitleLook`. `RenderedBlock.inner` /
  `inner_value` hold the inner rim, `tones` the letters' grey per pixel;
  `stroke` covers everything, so all of it is labelled. In the default
  `lettering_style_weights` they weigh 0.4 of 1.4. Ordinary blocks under
  `MIN_TITLE_PX=40` are drawn `outlined` instead.
- `pick_font(fonts, rng, config)`: uniform, or weighted by `font_style`.
- `font_charset(path)` (cached), `usable_text(text, charset)`,
  `wrap(text, per_line, max_lines)`.
- `render_block(lines, font_path, font_px, *, vertical, style, rng,
  furigana_prob=0, rotation=0, mark="", mark_gap=0.0, furigana_above=False,
  line_spacing=(1.25, 1.6), solid=False, dark_outside=None) -> RenderedBlock`:
  `dark_outside` picks a black or white outer border for title styles; `solid` closes
  the holes that the outline of self-crossing glyphs has (they would stay
  unlabelled); only the det-v4 blocks use it, older settings keep the holes; `mark` draws a loose mark (e.g. `!!`) `mark_gap` × size
  beside the text; `furigana_above` puts furigana over a horizontal line
  (titles);
  - vertical text uses raqm `ttb`, with columns right to left;
  - `fill` / `stroke` coverage maps are cropped tightly to the drawn text.

  Raises `ValueError` for an unknown style or when nothing was drawn.
- `composite(gray, mask, block, x, y) -> Box`: draws the outline, then the
  inner rim if any, then the letters (`tones` if set, else `fill_value`), and marks `stroke > 0.5` as `TEXT`.
- `is_visible(background, block, config)`: the block's outer colour must
  differ from the mean background under it by `min_contrast`. This keeps
  invisible text out of the labels. Known limit: the `outlined` style
  (white outline) is only placed on darker areas.
- `visible_share(background, block, blur_px, config) -> float`: share of the
  block's outermost colour that differs by `min_contrast` from the
  (blurred) art right under it. Stricter than `is_visible`, which big
  letters lying half on black hair pass.
- `is_readable(background, block, font_px, blur_px, config) -> bool`: the
  test all det-v4 blocks must pass. At least `min_visible_share` of the
  whole block and `min_letter_visible` of every letter-sized square must
  stand out, so no single letter vanishes in black art while labelled.
- `find_any_free_spots(occupied, size, rng, count, busy=None, max_busy=1.0)
  -> list[(x, y)]`: up to `count` random free positions, so it finds a spot
  whenever there is one (integral image; empty list if none); with a `busy`
  map, only where at most `max_busy` of the spot is busy. `busy_map(gray)`: drawn lines and edges; flat tone, black and
  fine screentone are calm.
- `place_note(...)` (same signature as `place_lettering`): one pen-written
  note, a paragraph (3-9 lines, sometimes in a drawn white box) or a tilted
  aside with an arrow or heart, in a handwriting font. Loses lines, then
  letters, until it fits; black, else white, else with a white rim.
- `place_lettering(gray, mask, occupied, corpus, fonts, rng, config) ->
  (Box, str) | None`: one block of 1-4 close-set lines of 72-220 px
  letters; shrinks 15 % per try when it fits nowhere, switches between
  plain and outlined when it doesn't stand out (title styles switch between a
  black and a white outer border instead). Edits the arrays in place;
  leaves them unchanged when it returns `None`.
- `place_paragraph(...)` (same signature): one printed paragraph
  (`paragraph_*` settings), on calm art or on a drawn box; loses lines, then
  letters until it fits; gets a white box when it can't be read.
- `make_blank_synthetic_page(shape, corpus, fonts, rng, config)`: like
  `make_synthetic_page`, on plain paper (`blank_page_prob`,
  `blank_note_prob`). Its record has no book, so no hints are looked up.
- `side_strip_weights`: white/grey/black strip weights (empty: equal).
- `place_side_text(...)` (same signature): one column along the left or
  right page edge, 30-92 % of the page height before fitting: a title
  (48-120 px) or editorial text (18-30 px), on the page or on a white, grey
  or black strip reaching the edge. Each failed try switches edge and
  shortens the text; columns under `MIN_SIDE_ASPECT=2` times as tall as
  wide are dropped. The strip is never labelled.
- `draw_bubble`, `draw_panel`, `draw_frame` (title frame),
  `find_free_spot(occupied, size, rng, tries)`, `degrade` (blur + JPEG
  round trip). Blocks on a bubble, panel or frame skip `is_visible`.
- `make_synthetic_page(base, base_dir, corpus, fonts, rng, config,
  avoid=None) -> (gray, mask, new_boxes, new_texts)`: keeps the page's real
  labels and adds blocks only where the page has no labels and outside the
  `avoid` regions.
- `make_synthetic_set(export_dir, out, count, fonts, *, split="train",
  seed=0, config=None, workers=1, hints=None) -> int` (blocks drawn):
  - with `hints`, each base page's ignore regions are passed as `avoid`;
  - writes `out/synthetic/<split>/` with records `syn_<n>`;
  - text comes from the same split's transcriptions;
  - page `n` uses seed `seed * 1_000_003 + n`, so the set is reproducible
    and identical for any number of `workers`;
  - `workers > 1` uses a spawn process pool (`_init_worker`, `_make_one`).
    Each worker runs one OpenCV thread, and `OMP/OPENBLAS/MKL_NUM_THREADS`
    are set to 1 for the pool and restored afterwards: on a 128-CPU pod, 120
    workers with full thread pools hit the thread limit.

## `synthetic/handwriting.py`

Pen-written notes from a font (det-v4), drawn at `SCALE=3` times the size.

- `PenConfig`: size jitter, tilt, offset, line drift, warp, stroke weight,
  line spacing, arrow length (in font sizes; `weight_px` in pixels).
- `render_note(lines, font_path, font_px, *, vertical, rng, arrow=False,
  heart=False, stagger=0.0, rotation=0.0, config=None) -> float32 array`:
  tightly cropped coverage map (0..1). Letters are drawn one by one, the
  note is bent by a smooth warp, strokes swell and fade, the note is tilted,
  then thickened until `MIN_LABELLED_INK=0.75` of its ink is in pixels at
  least half covered (the ones the mask labels). Tilting must stay before
  that step: done afterwards it blurred thin strokes out of the mask.
  Raises `ValueError` when nothing was drawn.
- `draw_arrow`, `draw_heart`: pen shapes; part of the note, so labelled.
- `labelled_ink(ink) -> float`.

## `testset/core.py` (was `testset.py`)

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
- **Hard-case set** (D10, 2026-12-22): same layout and review tool, for
  pages picked for titles, outlined/two-tone letters, side text and
  handwriting. Labels: whole letters including their outline; arrows and
  hearts belonging to a note are text; sound effects are not. No model
  output in drafts.
  - `build_hard_set(export_dir, page_ids, images=(), out=None, *,
    config=None, image_prefix="samples") -> TestSet`: test-split pages get
    the test set's drafts (`_draft_manga109_page`, shared with
    `build_test_set`); each outside image is stored grey as
    `<image_prefix>__<stem>` with no boxes and an empty mask. Keeps the
    order given. Checks everything (existing set → `FileExistsError`,
    unknown id → `KeyError`, duplicate or unreadable image →
    `ValueError`) before writing anything.
  - `MANUAL_STATUS = "manual"` (`box_status` of a drawn box),
    `MIN_BOX_PX = 4`.
  - `add_box(test_set, page_id, box) -> index`: corners rounded, box
    clipped to the page (reversed corners allowed), `texts`/`box_status`
    kept the same length; `ValueError` if under `MIN_BOX_PX`.
  - `remove_box(test_set, page_id, index)`: drops the box (its paint
    stays) and renumbers `flagged`; `IndexError` for a bad index.
  - `box_at(boxes, x, y) -> index | None`: smallest box containing the
    point (right/bottom edges outside).
  - `FillMethod`: `dark`, `light`, `outlined` (both polarities: a letter
    and its contrasting outline, whole), `local` (local threshold).
  - `fill_box(gray, mask, box, method, config=None) -> mask`: adds the
    letters found as `TEXT` (they may reach `pad_px` past the box); never
    removes paint.
  - `clear_box(mask, box, other_boxes=(), config=None) -> mask`: clears
    `TEXT` in the box plus `pad_px` (everything a fill can paint), except
    inside `other_boxes`; `IGNORE` stays.
  The callers save (`TestSet.save`).
- `apply_box_fix(test_set, page_id, box_index, fix, config=None)`:
  - `invert` / `local` first remove this box's own draft letters (including
    those sticking out of the box), then add the redo;
  - `tone` runs `remove_tone` on the saved mask (the page's other boxes are
    protected);
  - updates the flags, and a page with no flags left becomes `checked`;
  - the caller saves.

## `testset/review_tool.py`

- `MaskCanvas(QGraphicsView)`:
  - shows the page, the mask overlay (text red, ignore yellow) and orange
    frames around flagged boxes;
  - left-drag paints `TEXT` (or erases when `erase_mode` is on), right-drag
    always erases, the wheel zooms and
    middle-drag pans;
  - has an undo stack (30 strokes), `paint_line`, `toggle_mask` and
    `undo`;
  - `box_mode`: left-drag draws a box (dashed while dragging; calls
    `on_box_drawn(x0, y0, x1, y1)` when at least `MIN_BOX_PX` each way),
    a click calls `on_box_clicked(x, y)` at the press point; right-drag
    still erases. Click vs drag is decided in screen pixels (`CLICK_PX` =
    6): zoomed out, a click's wobble used to draw a tiny box, so the next
    fill ran on an empty box;
  - `fit()` fits the page to the view; the view re-fits on resize until
    the user zooms (wheel) or pans (middle-drag), and each page load fits
    again (the first page used to open at ~8 % zoom);
  - `show_flagged(boxes)` (orange frames, kept in `_frames`),
    `show_boxes(boxes, selected=None)` (thin yellow frame per box, cyan
    for the selected one), `set_mask(mask)` (one undo step, for fills).
- `ReviewWindow(QMainWindow)`:
  - keys: `P`/`N` previous/next in order (saves edits first), `A` approve,
    `U` next page to check, `E` eraser toggle (`eraser_action`,
    `set_erase_mode(on)`; kept across pages), `M` mask on/off, `[`/`]` brush size (1–60),
    Ctrl+Z, Ctrl+S;
  - boxes: `B` box mode (`box_action`, `set_box_mode(on)`; kept across
    pages); `select(index)`; `1`–`4` `fill(method)` (dark, light,
    outlined, local) on the selected box, which reports the pixels added
    or that it found nothing (then no undo step); `X` `clear_selected()` (spares
    other boxes); `Del` `delete_selected()`. New and deleted boxes are
    saved to `review.json` at once; the selection resets on each page;
    without a selection the status bar says "Select a box first";
  - `next_pending()` returns the index of the next page after the current
    one that isn't approved (wrapping), or `None`. `go_to_next_pending()`
    shows it, or stays put if there is none;
  - `approve()` jumps to the next page to check. If none is left, it reloads
    the current page so the old frames clear;
  - known limit: `save()` writes the window's whole `review.json`, so a
    window opened earlier can overwrite changes made since;
  - opens at the first page that isn't approved and saves on close;
  - approving clears the page's flags and writes its mask.
- `gray_to_qimage`, `mask_to_overlay`, `run(root)` (any review folder:
  `testset` or `hardset`).

## `__main__.py`

`python -m training.detection <command>`, where `--out` defaults to
`~/datasets/manga109-detector`. Commands:

- `export --manga109 DIR [--workers N] [--books ...]`
- `fonts [--font-dir]`
- `synthetic [--count 20000] [--split train] [--seed 0] [--workers N]
  [--hints FILE] [--style-weight STYLE=W ...] [--big-text-prob P]
  [--fill-weight STYLE=W ...] [--shout-prob P] [--title-prob P]
  [--lettering-prob P] [--side-text-prob P] [--note-prob P]
  [--recipe NAME] [--skip-unlabelled-ends]` (`--recipe` can't be combined with
  style or share options; `train` takes `--skip-unlabelled-ends` too)
  (workers default: CPUs − 1): exits with 1 if no fonts are found, 2 on a
  malformed `--style-weight` or `--fill-weight` (`fill_weights(items)`
  turns the `--fill-weight` items into a 7-weight tuple: the default
  weights for the first four styles, 0 for the new ones unless given)
- `hints --checkpoint PT --hints FILE [--data DIR] [--split train]
  [--manga109 RELEASE_DIR_OR_ZIP] [--score-threshold 0.2] [--hard-recall 0.6]
  [--limit N] [--device cpu] [--workers 1]`: writes page hints and prints
  counts as JSON; `--workers > 1` uses `make_hints_parallel` (same file)
- `erase-check (--checkpoint PT | --ctd) [--data DIR] [--split val]
  [--box-threshold 0.3] [--mask-threshold 0.5] [--limit N] [--device cpu]
  [--workers 1] [--hints FILE] [--partial-ratio 0 [R ...]] [--dark-level 170 [L ...]]`:
  scores the app's erase step with the checkpoint, or with CTD at the app's
  settings (`--ctd`; the thresholds then don't apply), and prints JSON
  (`evaluate/erase_check.py`). `--partial-ratio` and `--dark-level` give
  the partial-mask rule settings to score (every ratio × level; 0 = rule
  off, one `off` entry); a ratio outside 0–1 exits with code 2
- `testset [--count 200] [--seed 0]`
- `hardset --pages IDS.json [--images IMG ...]`: builds `<out>/hardset`
  (`build_hard_set`); exits 2 with a message on a missing/bad pages file,
  an existing set, an unknown id or an unreadable image
- `review [--set testset|hardset]`: opens the tool on `<out>/<set>`
- `train --run RUN [--data DIR] [--epochs 30] [--batch-size 16] [--lr 1e-3]
  [--crop 768] [--workers 8] [--limit-train N] [--val-pages N (default all)]
  [--val-hints FILE] [--val-workers 4] [--max-stray PX]
  [--log-every 50] [--no-pretrained] [--no-synthetic] [--device]
  [--warmup-steps 500] [--init-from PT] [--hints FILE] [--hard-repeat 1]
  [--mask-pos-weight 1] [--tversky-beta 0.5] [--select-by erase_score|score|score_v2]`:
  prints the last validation scores as JSON; resumes `RUN/last.pt` if present
- `evaluate --checkpoint PT [--data DIR] [--split val|val-hard|train|test|testset|hardset]
  [--limit N] [--device cpu]`: prints scores as JSON
- `validate --checkpoints PT [PT ...] [--hints FILE] [--val-pages N]
  [--max-stray PX] [--device cpu] [--workers 1]`: scores saved rounds the way
  training does; prints JSON with `best` (highest `erase_score`)
- `export-onnx --checkpoint PT --onnx OUT`: writes the ONNX file and checks
  it in `cv2.dnn`

## `model/network.py` (was `model.py`)

- Constants: `STRIDES = (8, 16, 32)`, `SIZE_MULTIPLE = 32` (input height and
  width must be multiples of it), `GRAY_MEAN`/`GRAY_STD` (ImageNet mean/std
  averaged over RGB).
- `DetectorConfig(pyramid_channels=128, head_convs=2, mask_channels=64,
  backbone="resnet34")`. Checkpoints from before the setting are ResNet-34.
- `BACKBONES`: `resnet34` and `regnet_x_3_2gf`, each a function
  `(pretrained) -> BackboneParts(stem, pool, stages, stem_channels,
  stage_channels)`. Both use torchvision's V1 ImageNet weights (same simple
  recipe), so a comparison shows the design, not better pretraining.
- `DetectorOutput(scores, distances, centerness, mask)`: per-stride lists of
  logits `(N,1,h,w)`, distances in pixels `(N,4,h,w)` (left, top, right,
  bottom; never negative), centerness logits; mask logits `(N,1,H,W)`.
- `TextDetector(config=None, pretrained=False)`:
  - the backbone named in the config (`ValueError` if unknown) with a 1-channel stem. With `pretrained=True` the
    torchvision ImageNet weights are downloaded and the stem's RGB filters
    are summed into one channel;
  - FPN (lateral 1×1 + top-down nearest upsampling + 3×3 smoothing) on
    strides 4–32;
  - shared box head on strides 8/16/32 (score, distances × learned
    per-level scale × stride, centerness); score bias starts at −4.6
    (probability ≈ 0.01);
  - U-Net-style mask head: stride-4 features → ×2 → joined with the stem's
    stride-2 features → ×2 → full resolution.
  - `forward(x)` takes `(N,1,H,W)` floats in 0..1 (paper = 1).
- `ExportWrapper(model)`: same network with sigmoid probabilities and a flat
  output tuple for ONNX. `output_names()` gives their order: `mask`, then
  `score_s`, `distance_s`, `centerness_s` for each stride `s`.

## `model/losses.py`

- `LEVEL_LIMITS = (40, 96)`: a box trains on stride 8 if its **short side**
  is ≤ 40 px, stride 16 if ≤ 96 px, else stride 32 (`box_level`). The short
  side is used because manga text columns are thin and tall.
- `LossConfig(center_radius=1.5, box_weight, centerness_weight, mask_weight,
  dice_weight, mask_pos_weight=1.0, tversky_beta=0.5)` (weights 1; the two
  last defaults give plain BCE + Dice, as det-v1).
- `grid_points(h, w, stride, device)`: cell centres `(i + 0.5) * stride`,
  row by row.
- `LevelTargets(labels, boxes, points, strides, fallback)`: all levels
  concatenated.
- `assign_targets(boxes, sizes, config)`: a point is positive for a box if
  it is inside it, within `center_radius × stride` of its centre and on the
  box's level; when several boxes qualify, the smallest wins. A box that no
  point covers (thin column, tiny text) gets the nearest **free** stride-8
  point, marked in `fallback`.
- `level_sizes(height, width)`: feature-map sizes per stride;
  `all_points(sizes, device)`: grid points of all levels.
- `image_targets(boxes, height, width, config, ignore_boxes=None) ->
  (labels, boxes, fallback, ignore)` (`ImageTargets`): one input's targets;
  `ignore` marks points inside an ignore box that are not positive.
  `PageDataset` calls it in the DataLoader workers so the training loop
  doesn't assign targets.
- `ignore_points(points, regions) -> (P,) bool`: points inside any region.
- `BatchTargets(labels, boxes, fallback, ignore=None)`: `(N, P)` /
  `(N, P, 4)` targets (`ignore` defaults to all false); `stack(items)`,
  `pin_memory()` (called by the DataLoader, for copies that don't make the
  CPU wait), `to(device)`.
- `centerness_target(points, boxes)`: FCOS centerness, 0..1.
- `decode(points, distances)`: distances → x0,y0,x1,y1.
- `mask_loss(logits, masks, config=None) -> (bce, overlap)`: both skip
  `IGNORE` pixels. BCE weighs `TEXT` pixels by `mask_pos_weight`; the
  overlap loss is `1 - (2TP+1)/(2TP + 2(1-β)FP + 2βFN + 1)` per image with
  β = `tversky_beta` (β = 0.5 is exactly the old Dice).
- `detector_loss(out, boxes, masks, config, targets=None) -> dict`:
  `total` (to back-propagate) plus detached `score` (focal loss over
  non-ignored points / positives in the batch), `box` (GIoU weighted by the centerness target, weight 1
  for fallback points, divided by the weight sum), `centerness` (BCE /
  positives), `mask_bce`, `mask_dice`. Computed in float32, for the whole
  batch at once; targets are assigned from `boxes` only when `targets` is
  `None`. Moving assignment to the workers made training steps ~1.6× faster
  on the B300. Leave `targets` on the CPU: the positive points are looked up
  before the copy, because on the GPU that makes the CPU wait.

## `model/inference.py`

Everything here except `predict` lives in `image_translator/providers/text_net.py`
(shared with the app) and is re-exported, as are `STRIDES` and `SIZE_MULTIPLE` in
`model/network.py`.

- `DEFAULT_LONG_SIDE = 1024`.
- `PreparedPage(image, scale, size)`; `Detections(boxes, scores, mask)` in
  page pixels (mask = text probability, page size).
- `prepare_page(gray, long_side)`: resize so the long side is `long_side`,
  pad with white to multiples of 32, scale to 0..1.
- `decode_boxes(scores, distances, centerness, *, score_threshold=0.3,
  nms_iou=0.5, max_boxes=500)`: NumPy only (shared with a future `cv2.dnn`
  provider); confidence = √(score × centerness); NMS with
  `cv2.dnn.NMSBoxes`.
- `to_page(page, boxes, scores, mask)`: undo the scale, clip to the page,
  crop the padding off the mask and resize it back.
- `predict(model, gray, *, long_side, score_threshold, device)`: one page
  through the PyTorch model.

## `train/data.py`

- `AugmentConfig(crop=768, long_side=1024, scale_range=(0.7, 1.3),
  around_text=0.8, min_visible=0.4, blur_probability=0.2)`.
- `training_records(data_dir, split="train", *, synthetic=True)`:
  `(folder, record)` pairs from `manga109/<split>` and, if present,
  `synthetic/<split>`.
- `PageDataset(items, config, seed, loss_config=None, hints=None)`: with
  `hints`, a page's ignore regions (of `base_page_id`, so synthetic pages
  use their base page's) are painted `IGNORE` into the mask and passed to
  `image_targets` after the crop. Returns `(image
  (1,crop,crop) float, mask (crop,crop) uint8, boxes (K,4), box targets)`
  (targets from `image_targets`); raises `ValueError` if `crop` is not a
  multiple of 32. Each sample's randomness comes from
  torch's generator (seeded per DataLoader worker and advancing per sample),
  so every epoch sees new crops.
- `augment(gray, mask, boxes, config, rng)`: rescale to `long_side × random
  scale`, crop (usually around a random box; white/background padding for
  small pages), keep boxes at least `min_visible` inside, then
  contrast/brightness/gamma jitter and sometimes blur. Never flips.
- `augment_page(gray, mask, boxes, regions, config, rng) -> (image, mask,
  boxes, regions)`: `augment` that also scales/moves `(J, 4)` regions,
  keeping any part inside the crop; same random draws and crop as `augment`.
- `with_hard_pages(items, hints, repeat)`: real pages whose hint is `hard`
  listed `repeat` times (synthetic pages never repeated).
- `worker_init(worker_id)`: one OpenCV thread per DataLoader worker.
- `collate(batch)`: stacked images and masks, boxes as a list, and a
  `BatchTargets`.

## `evaluate/scores.py` (was `evaluate.py`)

- `box_iou(a, b)`, `match_boxes(pred, truth, iou=0.5) -> hits`: greedy
  one-to-one matching, highest score first.
- `Scores`: running totals over pages; `add(page_id, detections,
  truth_boxes, truth_mask, iou)`; `summary()` gives box precision/recall/F1,
  mask precision/recall/F1/IoU (pixels with mask > 0.5, `IGNORE` skipped,
  summed over pages), `mask_f1_1px` (a pixel within one up/down/left/right
  step of the other mask counts), `block_recall` (labelled boxes with ≥
  `MIN_BLOCK_INK` = 30 text px whose text is ≥ 50 % marked), `score` = mean
  of box F1 and mask F1 (det-v1) and `score_v2` = mean of box F1,
  `mask_f1_1px` and `block_recall`.
- `evaluate_pages(detect, base_dir, records, *, iou)`.
- `split_records(data_dir, split, limit=None)`: `train`/`val`/`test` from
  the export, or a hand-checked set (`HAND_CHECKED` = `testset`,
  `hardset`, read from the folder of that name) with status `approved`
  only. `VAL_HARD` =
  `val-hard` is `synthetic/val`. `limit` takes an even spread over the whole
  list (until 2026-12-25 a limit of 300 left out the last val book).
- `scores_as_dict(scores)`: summary + raw totals for JSON.

## `train/loop.py` (was `train.py`)

- `TrainConfig`: paths, `epochs=30`, `batch_size=16`, `lr=1e-3`,
  `weight_decay=1e-4`, `warmup_steps=500`, `workers=8`, `pretrained`,
  `synthetic`, `limit_train`, `val_pages=None` (all), `val_hints`,
  `val_workers=1`, `max_stray=None` (CTD's level), `log_every=50`, `seed=109`,
  `device`, `init_from`, `hints`, `hard_repeat=1`, `select_by="erase_score"`,
  `compile=False` (`torch.compile`), `fused=False` (AdamW's single-kernel update),
  plus `augment`, `model`, `loss` configs.
- `SELECT_KEYS = ("erase_score", "score", "score_v2")`.
- `init_weights(model, path, device)`: loads a checkpoint's weights only;
  raises `ValueError` if its network settings differ.
- `lr_factor(step, total, warmup)`: linear warm-up, then cosine to 1 %.
- `raise_open_file_limit(target=65536)`: raises the soft open-file limit
  (Linux/macOS); DataLoader workers ran out of descriptors at 1024.
- `save_checkpoint(...)` (atomic `.tmp` + rename), `load_model(path,
  device)` (eval mode).
- `save_round(run, model, epoch, step, config) -> Path`: weights after a
  0-based `epoch` as `rounds/round-NN.pt` (1-based; no optimiser state, about
  90 MB). `load_model` reads it.
- `make_loader(config, items, hints) -> DataLoader`: shuffled training batches.
- `Trainer(config)`: network, optimiser and `step(batch, lr) -> losses`
  (plus `grad_norm`; tensors still on the device). Shared by `train` and the
  benchmark. `model` is always the uncompiled network, so checkpoints look
  the same with `compile`.
- `validate(model, config)`: `validate_detector` with the run's settings.
- `train(config) -> dict`: writes `config.json`, `metrics.jsonl`, `last.pt`
  `best.pt` and `rounds/` in `run_dir`; resumes from
  `last.pt` (with a fresh seed so epoch 0 isn't replayed), otherwise starts
  from `init_from`'s weights if set (fresh optimiser and schedule). With
  `hints`, hard pages are repeated and ignore regions used. `best.pt`
  follows the validation key `select_by` (`ValueError` for an unknown one). Resuming with another `select_by`,
  `val_pages` or `max_stray`, or with `val_hints` switched on or off, raises
  `ValueError`; a missing `val_hints` file fails before training. AdamW, bf16
  autocast and channels-last on CUDA, gradient clipping at 10. Raises
  `ValueError` without training pages or with fewer than one batch, and
  `FloatingPointError` on a non-finite loss or gradient. That is checked every
  `log_every` steps and before a round is saved, not every step (reading the
  loss makes the CPU wait for the GPU). Resuming with another network raises
  `ValueError`; resuming uses the new run's `fused` setting.

## `train/benchmark.py`

Times the real training step (`Trainer.step`, learning rate 0) in several
setups. Each model runs in its own process; nothing is saved but the results.

- `VARIANTS`: `plain`, `fused`, `compile`, `fast` (both).
- `Setup(backbones, batch_size, variant)`: several backbones = side by side.
- `ModelSpeed(backbone, pages_per_s, memory_gb, error, started, ended)`.
- `plan(backbones, batch_sizes, variants, together) -> list[Setup]`.
- `config_for(setup, backbone, base)`: the `TrainConfig` a setup means.
- `Together(count)`: shared flags instead of a barrier. Every model keeps
  training until all have warmed up and, later, until all have been timed; a
  failed or killed one stops the rest (`PartnerFailedError`).
- `GpuMonitor`: `nvidia-smi` samples; `summary(start, end)` gives mean power
  and most memory between two moments (`None` if unknown).
- `measure(setup, base, *, seconds=20, warmup=20, from_loader=False) -> dict`:
  one setup. By default 4 batches are repeated (what the GPU can do);
  `from_loader` reads new pages all the time (does the CPU keep up?), after
  throwing away the pages read ahead during the warm-up. Failures are
  reported in the result.
- `format_row(result) -> str`: one printed line.

## `model/onnx_export.py`

- `OPSET = 17`; `OnnxCheckError`.
- `export_onnx(model, path, *, height=1024, width=736)`: legacy TorchScript
  exporter (its plain graph loads in `cv2.dnn`), traced at one size; the
  network is fully convolutional, so `cv2.dnn` runs it at any multiple of 32.
- `run_cv2(path, image) -> list[np.ndarray]`.
- `check_onnx(model, path, sizes, atol=1e-3) -> float`: compares `cv2.dnn`
  with PyTorch on random pages of each size (distances relative to their
  size); raises `OnnxCheckError` on a load failure or a larger difference.

## `train/hints.py`

Page hints from a trained checkpoint (D10, det-v2). Stored as JSON lines in
their own file; `labels.jsonl` is never changed.

- `PageHint(id, ignore=[], ink_recall=None, hard=False)`.
- `unboxed_regions(found, label_boxes, shape, *, sfx_boxes=(),
  max_label_share=0.3, max_sfx_share=0.5, min_area=100, pad=4)`: found
  boxes that lie mostly outside the (4-px-grown) labels and are not mostly a
  sound effect, padded and clipped → ignore regions.
- `boxed_ink_recall(gray, mask, label_boxes, predicted) -> (recall, ink)`:
  share of dark (≤ `DARK_INK` = 170) `TEXT` pixels inside label boxes that
  `predicted` marks.
- `page_hint(record, gray, mask, detections, *, sfx_boxes, hard_recall=0.6,
  min_ink=200, mask_threshold=0.5)`: `hard` when the page has ≥ `min_ink`
  such pixels and recall < `hard_recall`; `ink_recall` is `None` below
  `min_ink`.
- `make_hints(detect, base_dir, records, *, sfx, hard_recall, min_ink)`.
- `make_hints_parallel(checkpoint, base_dir, records, *, workers, device,
  score_threshold, sfx, hard_recall, min_ink)`: the same hints from a spawn
  pool, one model copy per worker (`_init_worker` loads it with one torch
  thread; `_hint_one` per page; `imap`, `chunksize=4`, page order kept).
  `OMP/OPENBLAS/MKL_NUM_THREADS` are set to 1 for the pool and restored.
  The file is identical to one worker's. On the B300 pod, 6 workers did
  16,734 pages in 1 min 40 s.
- `write_hints(path, hints)` (atomic), `read_hints(path) -> dict`,
  `summarize(hints)` (counts for logs).
- `base_page_id(record)`: the record's id, or for a synthetic page its base
  page id `<book>__<index:03d>_<side>`.
- `paint_ignore(mask, regions)`: copy with `BACKGROUND` pixels in the
  regions set to `IGNORE` (labelled `TEXT` kept).

## `dataset/sfx.py`

Manga109 COO sound-effect outlines (`annotations_COO/<book>.xml`) as boxes
per exported page.

- `parse_coo(xml, book) -> {page_id: [Box]}`: polygon → bounding box;
  spreads wider than tall are cut at `width // 2` into `R` and `L` pages
  (clipped, as `pages.cut_spread`), others are `F`. Raises `Manga109Error`
  on bad XML.
- `read_sfx_boxes(release, books=None)`: reads a release folder or its
  `.zip`; raises `Manga109Error` if no COO annotations are found.

## `evaluate/erase_check.py`

How clean the app's erase step is with a checkpoint or with CTD (D10,
det-v3). It replaced the one-off det-v1/det-v2 vs CTD comparison scripts
and uses the same definitions, so detectors are judged the same way
(det-v1 1.840 % / 1,803, det-v2 1.064 % / 3,188 and CTD 0.832 % / 3,554
re-scored to exactly the earlier numbers).

It also scores the **partial-mask rule**, an experiment for the app's
erase step (not in the app): in a box where the mask covers less than
`ratio` of the box's dark pixels, erase all of them. Several settings are
scored from one prediction per page. Results: `docs/features/detector-training.md`.

- `GROW_PX = 6` (erase-area growth assumed; the app's restorer grows its
  mask 6–8 px), `LABEL_PAD = 4`, `COUNT_KEYS`. Both constants are pinned
  by a unit test: changing them breaks comparability with recorded numbers.
- `app_erase_mask(shape, boxes, mask) -> bool array`: the area the app
  would erase, built with the app's own
  `image_translator.pipeline.cropper.build_restoration_mask` (mask ∩ box;
  a box with < 8 mask pixels is erased whole). Needs the app's base deps
  (`pydantic`, `platformdirs`).
- `page_counts(gray, truth, label_boxes, boxes, mask) -> dict`: `ink` =
  dark (≤ `DARK_INK`) `TEXT` pixels inside the labelled boxes grown by
  `LABEL_PAD`; ink more than `GROW_PX` from the erase area is left, split
  into `left_outside` (outside every predicted box: a block never found)
  and `left_inside` (the mask missed it). `text`, `text_left_outside` and
  `text_left_inside` are the same counts for every `TEXT` pixel in those
  boxes, whatever its grey level (white letters, light letter bodies).
  Paint outside every padded labelled box is not counted. `stray` = erased pixels more than
  `GROW_PX` from any `TEXT`/`IGNORE` pixel and outside every labelled box;
  `pred`, `true`, `hits` (IoU-0.5 box matches). Rule off.
- `NEAR_PX = 2`: dark pixels this close to the mask count as covered.
- `Rule(ratio=0.0, dark_level=DARK_INK)`: frozen; one rule setting, ratio 0
  = off. `name` is `off` or e.g. `ratio0.2-dark120`. `OFF = Rule()`.
- `rules_for(ratios, dark_levels) -> list[Rule]`: every ratio × level in
  order, ratio 0 giving a single `OFF`; `[OFF]` when empty.
- `fill_partial_masks(gray, boxes, mask, rule) -> uint8 0/1 array`: the
  text mask the app would use with the rule. Per box (edges as in
  `build_restoration_mask`: rounded, inclusive right/bottom): skipped if
  its mask has fewer than the app's `MIN_MASK_PIXELS` (the app erases it
  whole anyway); otherwise, if fewer than `ratio` of its dark pixels
  (≤ `dark_level`) lie within `NEAR_PX` of the mask, all of them are added.
  Each box is judged on the original mask, so box order doesn't matter.
- `page_counts_for_rules(gray, truth, label_boxes, boxes, mask, rules) ->
  list[dict]`: `page_counts` once per rule, sharing the label work.
- `summarize(counts) -> dict`: `pages`, `ink_left_pct`,
  `left_outside_box_pct`, `left_inside_box_pct`, the same three as
  `text_left_pct`, `text_left_outside_box_pct`, `text_left_inside_box_pct`
  (share of all letter pixels), `stray_px_per_page`,
  `boxes`, `box_precision`, `box_recall`.
- `apply_hint(hints, record, truth, label_boxes, boxes) -> (truth, excused)`:
  the label mask with the page's hint regions as `IGNORE`, and a flag per box
  that matches no label and lies mostly in them (not counted in `pred`).
- `make_ctd()`: the app's `CTDDetector` at its default settings (weights
  download on first use). `ctd_predictor() -> Predictor`: page (grey) →
  `(boxes most confident first, page mask)`, run as the app does (RGB
  page, CPU `cv2.dnn`).
- `erase_check(checkpoint, data_dir, split="val", *, box_threshold=0.3,
  mask_threshold=0.5, limit=None, device="cpu", workers=1, rules=(OFF,),
  hints=None) -> dict`: with a checkpoint, predicts each page in this process; with
  `checkpoint=None`, scores CTD, which runs once in this process first (so
  its weights download once; workers downloading at once clashed on the
  same temp file) and then in each worker. Scores in `workers` spawned
  processes (same result for any `workers`). Returns `summarize(...)` for
  `rules[0]`, `split`, `detector` (`checkpoint` or `ctd`), the thresholds
  (checkpoint only), and `variants`: one summary per rule with `rule`,
  `partial_ratio`, `dark_level`. On the B300 pod, 2,384 val pages take
  about 25 s with a checkpoint (12 workers) and 7.5 min with CTD (13
  workers).

## `evaluate/validation.py`

Scores a round on the validation books; `best.pt` follows its `erase_score`.
Why and results: `docs/features/detector-training.md`, "How a round is picked".

- `MAX_STRAY = 3550`, `MAX_STRAY_WITH_HINTS = 1600`: erased art pixels per real
  page a round may have, CTD's level without and with hints.
- `erase_score(real, hard, max_stray=MAX_STRAY) -> float`: 100 minus the
  geometric mean of both sets' `text_left_pct` (each at least `FLOOR_PCT` =
  0.01); `hard=None` uses the real pages alone. Over `max_stray` it is always
  negative, below every round within the limit.
- `validate_detector(detect, data_dir, *, pages=None, hints=None, hard=True,
  max_stray=None, workers=1) -> dict`: real val pages (`pages` spread over the
  books, or all) and every `synthetic/val` page. Returns the box/mask scores
  and erase numbers of the real pages, the same as `hard_*`, and `erase_score`.
  Warns when there are no hard pages or the round is over the limit.
- `merge(parts) -> Scores`: totals of several `Scores`.

## `evaluate/pool.py`

- `score_in_pool(score, items, *, workers, initializer, initargs=())`: yields
  `score(item)` in order from spawned processes (1 = this process) while
  `items` runs the detector here. Reads at most `WAITING_PER_WORKER` = 8 pages
  per worker ahead, so masks don't fill the memory. Errors are passed on.
