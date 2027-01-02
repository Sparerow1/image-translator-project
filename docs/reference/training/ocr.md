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
| `dataset/packs.py`, `dataset/crops.py` | the block pack format; real blocks cut out |
| `model/` | vocabulary, network, reading, ONNX export |
| `train/` | batches, training loop, scores, benchmark |
| `__main__.py` | `read`, `clean`, `corpus`, `draw`, `crops` and `train` |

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
  (marks lying across a column, look-alike old kanji, faulty arrows of one font).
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
  `unlabelled` (page id → boxes of unlabelled text), and the top and bottom `PAGE_EDGE`
  (6 %) of each page.
- **`BlockMaker(corpus, fonts, art=None, config=None)`**: `make(rng)` draws a random block,
  `draw(text, rng)` a given text. Both return a `DrawnBlock`.
- **`write_packs(maker, out, count, *, seed, workers) -> Counter`**: writes `0000.tar` (PNG) and
  `0000.jsonl` per 5,000 blocks; skips complete packs, redraws short ones. `run.txt` holds a
  hash of the inputs: raises `ValueError` if the folder's packs came from others. Raise
  `DRAWING_VERSION` (now 2) when the drawing code changes. Worker processes are spawned.
- **`read_pack(out, number)`**: yields `(picture, entry)`. Raises `ValueError` if they don't match.

## `dataset/packs.py`

- **`PackWriter(out, number)`**: context manager; `add(image, entry)`. The `.jsonl` appears only
  when the pack is complete.
- **`PackSet(folders)`**: every block of some pack folders, read straight from the tar without
  unpacking. `texts`, `boxes` (the box inside a real block's margin, or `None`), `sizes`,
  `image(index)`. Raises `ValueError` if a tar and its listing disagree.
- **`pack_numbers(folder)`**, **`read_entries(folder, n)`**, **`read_pack(folder, n)`**.

## `dataset/crops.py`

- **`write_crops(root, records, blocks, out) -> Counter`**: the `keep` blocks of a split, with a
  16 px margin, as packs. Raises `FileExistsError` if `out` isn't empty.

## `model/vocab.py`

Re-exports the app's `image_translator/providers/ocr_net.py`.

- **`Vocab(chars)`**: `encode`, `decode` (stops at the end token), `covers`. Tokens 0-3 are
  padding, start, end and unknown.

## `model/network.py`

- **`OcrConfig`**: vocabulary size, width, heads, layers, `max_length`, dropout.
- **`OcrNetwork(config, pretrained=False)`**: `encode(images, sizes)` → features and padding
  mask, the same whatever the padding (everything outside a block is zeroed inside the
  ResNet); `forward(images, sizes, tokens, wanted=None)` → scores of each next character
  (training), or only those of the `wanted` places counted through the batch;
  `start_writing` and `write_next` write step by step, with the same results.
- **`grid_positions(rows, columns, width, used)`**: row and column codes per picture; columns
  count from each picture's last used column.

## `model/reading.py`

- **`prepared_size(width, height)`**, **`prepare(gray)`** (from the app's `ocr_net.py`): twice the page size, within an area and
  side limit, shape kept.
- **`similar_batches(sizes, batch)`**: groups of `batch` pictures of similar height, then width.
- **`balanced_batches(sizes, count) -> list`**: exactly `count` batches of similar pictures,
  each about as heavy (padded area plus `BLOCK_COST` per block). Raises `ValueError` if
  `count` is 0 or more than the pictures.
- **`stack(images)`**: one uint8 batch padded with white to multiples of 16, and the sizes.
- **`as_input(pictures, device)`**: those bytes as the network's input (white 0, black -2).
- **`read_blocks(model, vocab, images, *, batch=64) -> list[Reading]`**: greedy reading with a
  confidence, in input order.

## `model/onnx_export.py`

- **`export_onnx(model, vocab, path) -> Path`**: one ONNX file with the network, the loop that
  writes the text and the characters. Reads one block per call.
- **`check_onnx(model, vocab, path, blocks, atol=1e-3) -> float`**: compares ONNX Runtime with
  PyTorch; returns the largest confidence difference. Raises `OnnxCheckError` if a text
  differs, or a confidence by more than `atol`.

## `train/score.py`

- **`letters(text)`**, **`score_readings(readings, labels)`**: `cer`, `exact`, `mostly_wrong`,
  `blocks`, `characters`. Raises `ValueError` when no block has letters.

## `train/data.py`

- **`AugmentConfig`**, **`cut(image, box, rng=None, jitter=0)`** (the app's 4 px padding; edges
  move outwards more than in), **`augment(gray, rng, config)`**.
- **`collate(items)`**: `(pictures, sizes, tokens so far, wanted, next tokens)`; `wanted` are
  the places of real letters and the end.
- **`BlockDataset(packs, vocab, config)`**: items are `(block, seed)`.
- **`BlockBatches(packs, real, drawn, *, batch, real_share, seed, start, steps)`**: each batch
  depends on the seed and its step only; `batch` is the average; 256 batches are planned
  together, and no block comes again before all of its kind came once. Raises `ValueError`
  without blocks.

## `train/loop.py`

- **`TrainConfig`**: pack folders, vocabulary, steps, batch, rates, `device` and more.
- **`train(config) -> dict`**: trains or resumes; validates every `round_steps`; logs power
  and memory. Raises `RuntimeError` (no NVIDIA GPU), `ValueError` (missing packs, or
  `last.pt` from other settings or input version), `FloatingPointError` (loss no longer a
  number).
- **`Trainer(config, network, device, pretrained)`**: `step(batch, step, rate)` → loss and
  gradient size, still on the GPU.
- **`training_blocks(config, vocab, longest)`**, **`make_loader(config, blocks, vocab, start)`**.
- **`INPUT_VERSION`** (2): stored in checkpoints; `load_model` and resuming refuse others.
- **`open_device(name)`**, **`load_model(path, device)`**, **`validate(...)`**, **`usable(...)`**,
  **`hide_letters(tokens, share)`**, **`validation_blocks(packs, limit)`**.

## `train/benchmark.py`

- **`measure(config, batch_sizes, seconds=20, from_loader=False)`**: yields per batch size
  `blocks_per_s`, `steps_per_s`, `power_w`, `gpu_memory_gb`, or `error` if it doesn't fit.
