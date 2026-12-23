# Detector training data (custom text detector, D10)

## What it does

This feature builds the data for the project's own text detector. The
detector will find text-block **boxes** and a pixel **mask** of the
letters, replacing CTD once it matches or beats it. The source is the local
Manga109 v2026 release, which is academic-only and never committed (D9).
Only dialogue is used; sound effects (COO) are left for later.

Manga109 gives boxes but no pixel masks, so the masks are made three ways:

1. **Auto masks on real pages.** Inside each box, ink is split from paper,
   and shapes that continue outside the box (bubble borders, art) are
   dropped. A quality check then decides whether the mask is trustworthy:
   - passing boxes give their letters;
   - failing boxes (screentone, art or grey behind the text) become
     *ignore* (grey). The model's mask is not graded there, while its box
     still is.
2. **Synthetic pages.** Japanese text is drawn with 13 open-licence fonts
   onto empty areas of real training pages. Because every stroke is drawn by
   the tool, the masks are exact, including on busy art. The text comes from
   training-split transcriptions only.
3. **Hand-checked test set.** 200 pages from the 11 test books (never
   trained on) get draft masks for every box. Claude does a first pass, and
   the user corrects and approves pages in a brush tool. Only approved pages
   count when the detector is scored against CTD.

## How to run it

From the repo root:

```bash
pip install -e ".[train-data]"   # fonttools + PySide6
python -m training.detection export --manga109 Manga109_released_2026_05_21
python -m training.detection fonts
python -m training.detection synthetic --count 20000   # best run on the training machine
python -m training.detection testset                    # once; refuses to overwrite
python -m training.detection review                     # the brush tool
```

Output goes to `~/datasets/manga109-detector` (outside the repo and outside
OneDrive): `splits.json`, `manga109/<split>/`, `synthetic/<split>/` and
`testset/`.

**Review tool keys:**
- left-drag paints letters, right-drag erases; `E` (or the Eraser button)
  makes left-drag erase until pressed again, for touchpads that can't
  right-drag. The status bar shows `ERASING` or `painting`;
- `[` / `]` change the brush size, the wheel zooms, middle-drag pans;
- `M` turns the mask on and off;
- `A` approves the page and jumps to the next page that isn't approved
  (wrapping round to the start); `U` jumps there without approving; `N` / `P`
  step to the next / previous page in order;
- Ctrl+Z undoes.

Orange frames mark boxes that still need the brush.

## How it's implemented

All code is in `training/detection/`, documented in
`docs/reference/training/detection.md`:

- `manga109` reads the annotations; `splits` assigns books 87 / 11 / 11 by
  a seeded shuffle; `pages` cuts each spread into a right and a left page.
- `automask` builds the box masks and runs the quality check; `export`
  writes the files.
- `fonts` downloads the fonts; `synthetic` draws the text blocks.
- `testset` builds and fixes the test set; `review_tool` is the brush tool;
  `__main__` is the command line.

## Status (2026-12-19)

- **Full export done:**

  | Split | Pages | Boxes | Boxes with an auto mask |
  |---|---|---|---|
  | train | 16,734 | 126,696 | 96.0% |
  | val | 2,384 | 17,159 | 96.6% |
  | test | 2,086 | 15,743 | 95.4% |

  That covers all 159,598 Manga109 text boxes and takes 7.4 GB. Spot checks
  of passing boxes (several samples of 30–60 across the work, including QA)
  found no wrong masks.
- **Synthetic tool done:** the 13 fonts are downloaded. Only trial sets were
  generated; the full 20k set should be made on the training machine rather
  than uploaded.
- **Test set:** 200 pages and 1,635 boxes. In the first pass, 88 boxes
  failed the auto check: 47 drafts were accepted, 2 were redone as
  light-on-dark text, and 39 are left for the brush, on 22 pages (mostly
  text on screentone and handwriting over art).
- **User's review (2026-12-20):** the user approved all 200 pages. Claude
  then compared every mask with its draft:
  - 10 pages still had screentone dots marked as letters. A `tone` pass
    removed the single dots in 21 boxes, and `reopen` sent those pages back
    to `checked` with notes. Clumps, dots touching letters and one black
    patch (PrismHeart 088) are left for the brush.
  - Before the pass, the masks were backed up to
    `~/datasets/manga109-detector/testset-backup-2026-12-20-masks` and
    `testset-backup-2026-12-20-review.json`.
  - The pass was run from a short script (`apply_box_fix` + `reopen`).
    There is no CLI or review-tool button for it.
  - **Status after the pass:** 190 `approved`, 10 `checked`.
  - **Re-check (2026-12-20):** a review window that was opened before the
    pages were sent back overwrote `review.json` when it closed. Claude sent
    the pages back again. Approve then stepped through pages in order, so
    the user never reached the 10; it now jumps to the next page to check.
    The user then approved all 10, but erased nothing and painted over the
    areas the notes said to erase, possibly because right-drag (erase)
    doesn't work on their touchpad. The user confirmed that right-drag
    doesn't erase. Claude added the Eraser toggle (E), reset the 10 pages
    to the post-tone-pass masks and sent them back. The state before the
    reset (with the user's paint) is in `testset-backup-2026-12-20b-*`.
    Status: 190 `approved`, 10 `checked`.
  - **Not fixed, by the user's choice:** on 5 pages the user's paint covers
    whole areas, not just the ink (BurariTessen 099, HealingPlanet 007,
    MemorySeijin 057, ParaisoRoad 035, PrismHeart 035). On 15 pages, text
    with no Manga109 box (margin notes, captions, a sound effect) was
    painted. Both are still in approved pages; see `docs/PROGRESS.md`.

## Tests

- **Unit:**
  - `tests/unit/test_training_manga109_splits_pages.py`;
  - `test_training_automask.py`, with regressions for letters touching the
    box edge and for bubble borders counted as paper;
  - `test_training_synthetic_fonts.py` (network mocked);
  - `test_training_testset.py`, with regressions for stale draft pixels,
    letters in gutter slivers, and the `tone` pass removing bold letters or
    letters with a thin halo.
- **Integration:** `tests/integration/test_training_detection_data.py`
  runs export → synthetic → test set → CLI on a fake Manga109
  (`fake_manga109` in `tests/conftest.py`), plus the partial re-export
  regression.
- **E2E:** `tests/e2e/test_training_review_tool.py` drives the brush tool
  with pytest-qt: paint, erase, undo, approve, navigation, and a reopened
  page shown first with its boxes framed.

## det-v2 additions (2026-12-20)

`synthetic` can weight fonts by style (`--style-weight`), draw big title
blocks (`--big-text-prob`), uses two more OFL fonts (Rampart One, Train
One: outlined letters) and, with `--hints`, keeps drawn text off a base
page's unlabelled text. Page hints (`hints` command, `train/hints.py`) live in
their own file; exported labels are unchanged. See
`docs/features/detector-training.md` ("Fine-tuning for missed text").

## det-v3 additions (2026-12-21)

`synthetic` adds three letter styles, chosen with `--fill-weight STYLE=W`
(default 0, so old settings give identical pages): `screentone` and
`crosshatch` (thin outline, letters filled with dots or lines) and `panel`
(light letters on a dark panel; only the letters are text). `--shout-prob`
draws big slanted shouts with endings (`!!`, `っ!!`, `ー`) and sometimes a
loose mark beside them; `--title-prob` draws heading lines, some with
furigana above and a frame. `hints --workers N` makes hints in parallel
(identical file). `PRESET=det-v3` in `training/runpod/setup.sh` sets all
of these.

## det-v4 additions (in progress, 2026-12-22)

On the hard-case set det-v3's mask covers 91 % of the letter pixels in
20-35 px letters, but 36 % at 100-160 px, 26 % above that and 56 % in side
columns. Cause: its synthetic pages had few big letters. Blocks go to
random spots and are dropped when they don't fit, so only 32 % of the
blocks over 130 px were placed (18 on 300 pages).

`synthetic` therefore has new block kinds, placed before all others:

- `--lettering-prob P`: share of pages with one block of large lettering
  (1-4 close-set lines); placed on 72 % of the pages that ask for it;
- `--side-text-prob P`: share of pages with a tall column at the page edge
  (big title or long editorial line, with or without a strip); 95 %.

- `--note-prob P`: share of pages with 1-4 pen-written notes: paragraphs
  like diary pages and author comments, and short tilted asides with
  hand-drawn arrows and hearts (labelled, as they belong to the note).
  Letters are uneven, strokes thin and crooked; notes go where little is
  drawn. 99.7 % find a place. det-v3 covers 77 % of their pixels; 24 % of
  the notes are less than half covered.

**Every letter must be readable (2026-12-22).** Drawn text used to be judged
by its average, so single letters vanished in black art but stayed labelled:
21 of 125 lettering blocks had a letter more than half hidden, now 1 of 108
(150 pages, QA's measure). Several spots are tried, then plain/outlined is
switched, then lettering shrinks. The cost is fewer pages with lettering
(83 % before, 72 % now); a higher `--lettering-prob` makes up for it.

**Title letters (2026-12-22).** Covers and chapter titles rarely use plain
letters. Large lettering now also draws four styles, on just over a quarter of its
blocks; borders and shadows belong to the letter, so they are labelled:

- `double_rim`: two borders in opposite tones;
- `split`: two borders, the letters half light and half dark;
- `gradient`: one border, the letters fade from light to dark;
- `shadow`: a solid block shadow to one side.

The outer border is black or white, whichever stands out from the art. Side
text and notes don't use these styles. Ordinary blocks can, through
`--fill-weight split=0.1` (letters under 40 px are drawn outlined instead);
that option doesn't change the lettering mix, and ordinary blocks only get the
older average-based visibility check.

**Use the det-v3 hints** (`--hints .../hints-det-v3.jsonl`) for these pages, so
drawn text keeps off real titles Manga109 left unlabelled: 12,108 regions on
5,859 pages, against 8,439 on 4,778 from det-v1. det-v3 still misses some
(e.g. the header on `TotteokiNoABC__003_L`), and 15 % of det-v1's regions are
not in its list (not checked whether those are real text). The file is local
only, made with `hints --checkpoint .../det-v3/best.pt --hard-recall 0.75
--manga109 <folder with annotations_COO>`.

All default to 0; older settings give identical pages.

**What det-v3 misses, measured (2026-12-23).** Scripts and pictures (local
only): `~/datasets/manga109-detector/crop-study/`.

- *Big letters: size, not crop.* A 768 px window marks as much of a big title
  as the full page (86 % vs 87 % at 100-150 px). On the hard set, halving the
  page raises shapes over 160 px from 26 % to 59 %, but drops those under 40 px
  from 59 % to 46 %. Only 0.08 % of the real boxes have letters of 100 px or more.
- *Printed text outside the story.* `LoveHina_vol14__074_R` is 99 % missed. Six
  horizontal lines on a blank page: 0 % marked; on a real page 57 %. Likely
  cause: 665 cover, contents and publisher pages without a single box.
- *Notes:* 59 % marked on average, 31 % of them less than half, although 81 % of the
  ink lies in a found box. *Side text:* titles 94 %, small print 67 %.
- *Title styles* are fine at 72-110 px (92-96 %), except `shadow` (66 %).

**The det-v4 recipe** (`--recipe det-v4 --skip-unlabelled-ends`,
`PRESET=det-v4`), chosen with the user:

- 26,000 pages (real pages stay about 39 % of the samples), 896 px crops;
- share of all training samples showing each kind (600 pages measured): notes
  20 %, large lettering 14 %, printed paragraphs 10 %, side text 8 %, any of
  them 39 %;
- lettering 100-300 px before shrinking (15 % end up at 150 px or more), more
  shadow titles; notes up to 16 lines; side text mostly small print;
- *printed paragraphs:* 2-14 even lines in text fonts, about three quarters
  horizontal, some on a white, grey or black box (not labelled);
- 8 % of the pages are plain paper with only paragraphs or notes, sometimes
  with a title; they carry no real page's labels or hints;
- unlabelled pages among a book's first and last 4 double pages are left out,
  as training pages and as bases.

A tiny local trial (1,200 pages, 2 epochs) ran cleanly and moved the right way:
hard-set text left 25.6 -> 25.5 %, art erased 4,613 -> 1,829 px/page, six
horizontal lines on a real page 57 -> 82 %. Watch the ordinary pages: tolerant
mask F1 on 60 val pages fell from 0.867 to 0.850.

Known limits: a side column can cover real edge text that has no label and
no hint; about 1 % of the new blocks are only dots (「……」).

## Hard-case set (2026-12-22)

The gallery showed the detectors failing on text Manga109 rarely boxes:
outlined and two-tone titles, side and editorial text, handwritten notes
with arrows. The val split and the 200-page test set can't measure that
(the text has no box there), so a second hand-checked set targets it.

- **Pages (61):** 41 test-split pages (all 11 test books, none in the test
  set), picked by eye from a ranking of pages with text det-v3 found
  outside Manga109's boxes, failed auto masks and tall columns at the page
  edge (titles 14, handwriting/notes 12, side/editorial text 8, shouts 5,
  a dark page, an SFX-only page); plus 20 of the user's local modern
  sample pages. det-v3 only chose pages; it is not in the labels. The
  ranking script and picks live in `~/datasets/manga109-detector/hardset-pick/`
  (local only).
- **Drafts:** the test set's drafts for Manga109's dialogue boxes; nothing
  else. The user draws a box around every other text block in the review
  tool and fills it (`1` dark, `2` light, `3` outlined = letter and
  outline, `4` local threshold), then corrects with the brush.
- **Labels:** whole letters including their outline; arrows and hearts
  that belong to a note are text; sound effects are not (no paint, no box).
- **Build and review:**

  ```bash
  python -m training.detection hardset --pages ids.json --images page1.png page2.png
  python -m training.detection review --set hardset
  ```

  Score approved pages with `--split hardset` (`evaluate`, `erase-check`).
- **Which number to read:** `text_left_pct` counts every painted letter
  pixel inside the labelled boxes, including white letters and light letter
  bodies; `ink_left_pct` counts only the dark ones. First results:
  `detector-training.md`, "Hard-case set results".

## Known limits

- The `outlined` synthetic style (white outline) is only placed on darker
  areas.
- Running `invert` and then `local` on the same box merges both results;
  the brush check covers this.
- Some easy boxes fail the auto check and become *ignore*. That costs a
  little training data but never teaches wrong labels.
