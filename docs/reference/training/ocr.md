# `training/ocr/`

## Overview

Data tools for the project's own OCR model (D13). They turn Manga109's
transcriptions, as exported by `training.detection export`, into clean training
labels. Nothing here ships with the app. Feature overview:
`docs/features/ocr-training-data.md`.

| Module | What it holds |
|--------|---------------|
| `dataset/labels.py` | one spelling per symbol; text comparison helpers |
| `dataset/clean.py` | keep / review / drop verdict per text block |
| `dataset/reader.py` | MangaOCR reads every block, to point at odd labels |
| `synthetic/corpus.py` | text sources → one collection |
| `synthetic/fonts.py` | the 33 fonts, in their own cache folder |
| `synthetic/render.py` | one text → its letters |
| `synthetic/generate.py` | finished blocks, written in packs |
| `__main__.py` | `python -m training.ocr read`, `clean`, `corpus` and `draw` |

## `dataset/labels.py`

- **`normalize_label(text) -> str`**: folds dots, dashes, waves, quotes, hearts,
  circles and full-width letters and digits to one form each, and drops line breaks
  and spaces except between plain Latin words (not around `&`, after `!!`, or between
  digits). Applies NFKC, so `①` becomes `1`, as in the
  app. `―` becomes `ー` only before a small っ; elsewhere it can be a real dash.
- **`spoken(text) -> str`**: letters and digits only, without `ー`.
- **`edit_distance(a, b) -> int`**: Levenshtein distance.

## `dataset/clean.py`

- **`Verdict`**: `KEEP`, `REVIEW` (left out of training until checked), `DROP`.
- **`Block`**: one text block: `page`, `index`, `book`, `image`, `box`, `text`
  (normalized), `verdict`, `reasons`, `read` (MangaOCR's text), `error` (its error
  against the label) and `hard` (error above 0.5).
- **`clean_page(record, reads=None) -> list[Block]`**: judges one page. Drops `empty`,
  `too_small` and `duplicate`; reviews `same_box_other_text`, `reads_as_another_block`,
  `label_shorter_than_text` and `label_longer_than_text`. Raises `ValueError` if `reads`
  doesn't match the blocks.
- **`apply_decisions(blocks, decisions) -> int`**: applies checked answers
  (`{"<page>#<index>": {"verdict": "keep"|"drop", "text": optional}}`) in place and
  scores corrected labels again. Raises `ValueError` for an unknown block or verdict, or
  a kept block without text.
- **`read_reads(path)`**, **`write_blocks(blocks, path)`**, **`summarize(blocks)`**: files
  and counts.

## `dataset/reader.py`

- **`read_pages(root, records, out, read_batch) -> int`**: appends one line per page to
  `out`; skips finished pages.
- **`finished_pages(path) -> set[str]`**: pages already read. **Side effect:** cuts a
  half-written last line off the file.
- **`page_crops(root, record)`**: the page's blocks as 224x224 crops, padded as in the app.
- **`read_sorted(crops, lengths, read_batch)`**: batches by label length, returns input order.
- **`load_manga_ocr() -> ReadBatch`**: greedy MangaOCR on the GPU, else the CPU.

## `synthetic/corpus.py`

- **`read_aozora(path)`**, **`read_tatoeba(path)`**, **`read_labels(path)`**: raw texts of each
  source. Aozora: modern spelling and out of copyright only. Labels: `keep` blocks only.
- **`sentences(text) -> list[str]`**: normalized sentences of 2-60 characters with kana.
- **`common_kanji() -> frozenset[str]`**: the 2,965 kanji of JIS X 0208 level 1.
- **`Corpus`**: `lines` by source, `rare` (character → up to 40 sentences), `lengths` of real
  blocks, `charset`. `save(path)` and `load(path)` use JSON.
- **`build_corpus(labels, sources, drawable, *, max_lines, workers, seed) -> Corpus`**:
  a random sample per source plus sentences for each rare character. The result doesn't
  depend on `workers`.
- **`to_manga(sentence, length, rng, must_have="") -> str`**: shortens a sentence to a speech
  bubble; `must_have` stays in.

## `synthetic/fonts.py`

- **`download_ocr_fonts(font_dir=OCR_FONT_DIR) -> list[Path]`**: fetches missing fonts. Raises
  `FontDownloadError`.
- **`ocr_font_style(path) -> str`**: `mincho`, `gothic`, `handwriting`, ... or `other`.

## `synthetic/render.py`

- **`drawable_chars(font)`**: characters with a visible glyph.
- **`usable_chars(font, vertical)`**: the same without glyphs that would show something else
  (marks lying across a column, look-alike old kanji).
- **`Look`**: font, size, direction, spacing, furigana, outline, unevenness, rotation.
- **`to_cells(line, chars, vertical, rng) -> list[Cell]`**: picks a printed form per symbol
  (`…` may be `……`). Raises `CannotDrawError` for a character the font lacks.
- **`break_lines(text, count, rng) -> list[str]`**: never before a mark or small kana,
  preferably where a phrase starts.
- **`render_text(text, line_count, look, rng) -> (letters, letters + outline)`**: coverage
  maps 0..1, cropped to the ink.

## `synthetic/generate.py`

- **`BlockConfig`**: shares of sources, lettering styles, backgrounds and so on.
- **`ArtPatches(root, records, unlabelled)`**: `pick(height, width, rng)` returns a piece of a
  real page without known text, or `None`. Skips pages without labels or missing from
  `unlabelled` (page id → boxes of unlabelled text).
- **`BlockMaker(corpus, fonts, art=None, config=None)`**: `make(rng)` draws a random block,
  `draw(text, rng)` a given text. Both return a `DrawnBlock`.
- **`write_packs(maker, out, count, *, seed, workers) -> Counter`**: writes `0000.tar` (PNG) and
  `0000.jsonl` per 5,000 blocks; skips complete packs, redraws short ones. `run.txt` holds a
  hash of the inputs: raises `ValueError` if the folder's packs came from others. Raise
  `DRAWING_VERSION` when the drawing code changes.
- **`read_pack(out, number)`**: yields `(picture, entry)`. Raises `ValueError` if they don't match.
