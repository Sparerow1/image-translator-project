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
| `__main__.py` | `python -m training.ocr read` and `clean` |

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
