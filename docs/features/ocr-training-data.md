# OCR training data (D13)

## What it does

Prepares Manga109's text blocks for training our own OCR model from scratch. A
developer tool: the app doesn't use it.

```bash
python -m training.ocr read    # MangaOCR reads every block (GPU, about 20 min; resumes)
python -m training.ocr clean --decisions ~/datasets/manga109-ocr/decisions-train.json
```

Input is the detector export (`docs/features/detector-training-data.md`). Output is
`~/datasets/manga109-ocr/`, outside the repo and OneDrive (D9): `train.jsonl`,
`train-summary.json`, `mangaocr-train.jsonl`, `decisions-train.json`. Train on blocks
whose `verdict` is `keep`.

## How blocks are judged

- **One spelling per symbol**, since annotators typed the same mark in several ways.
- **MangaOCR's reading is a pointer, never the answer.** In a sample of 42 blocks it
  strongly disagreed with, about 40 labels were right: the lettering was handwritten,
  outlined, slanted or tiny. These are kept and marked `hard`.
- **Dropped:** empty, too small to read, duplicates.
- **Set aside:** the label seems to have too much or too little text for its box.

Code: `docs/reference/training/ocr.md`.

## Result on the 87 training books (2026-12-29)

| | Blocks |
|---|---|
| Keep | 126,473 (1,851 hard) |
| Review, left out, not looked at | 146 |
| Drop | 77 |

- 257 blocks were checked against the page by the agent: 138 fine, 67 corrected, 52 dropped.
- 2,876 different characters, 691 of them seen fewer than five times: synthetic text has
  to cover these.
- Not checked: labels that are wrong by only a few characters.
- The test books are never read or cleaned here; `--split val` works for validation books.

## Drawn (synthetic) blocks

Manga109 alone has too few examples of rare characters, so text is also drawn as
manga lettering, with the exact label known.

```bash
# Text sources (docs/DECISIONS.md D13), once, into ~/datasets/ocr-text/:
#   huggingface.co/datasets/globis-university/aozorabunko-clean  aozorabunko-dedupe-clean.jsonl.gz
#   downloads.tatoeba.org/exports/per_language/jpn/jpn_sentences.tsv.bz2  (updated weekly)
python -m training.ocr corpus --aozora <file> --tatoeba <file>     # under a minute
python -m training.ocr draw --count 100000 --packs ~/datasets/manga109-ocr/synthetic
```

`draw` also needs the detector export, its page hints and the sound-effect annotations
(`--data`, `--hints`, `--sfx`). About 100,000 blocks and 600 MB in five minutes with 6
processes.

- **Text:** 30 % Manga109 labels, 25 % Tatoeba, 25 % Aozora, 20 % aimed at rare
  characters (fewer than 50 times in the labels). 3,512 characters: those in the labels
  plus Japan's 2,965 everyday kanji (JIS level 1). Texts are as long as real ones.
- **Look:** 88 % columns; 33 open-licence fonts (print, handwriting with added wobble,
  display); furigana; `!?` side by side; bubbles, screentone, white on black, real art.
  Sizes, sharpness and paper were matched to 300 real crops.
- **The label is what is drawn.** A font is used only for text it can draw correctly:
  some have no upright `ー` for columns, or draw 俠 like 侠. Arrows are never turned.
- **Art comes from training pages only**, away from labelled text, text our detector found
  and sound effects; pages without any label are skipped.

Known limits:

- Furigana is random kana; the model only has to learn to skip it.
- Fonts are tidier than real handwriting; the real blocks have to teach the messiest.
- About 2 % of the art pieces (0.3 % of blocks) still hold a page number, logo or short
  word that isn't in the label. Accepted: real crops have them too.
- SlacksideOne's `↓` and `⇒` are faulty and not used with it (since drawing version 2).
- Art pieces keep off the top and bottom 6 % of a page, where page numbers stand (version 2).
- Drawing workers are started fresh (spawned), never forked: a fork can hang.
- Six symbols no font has (☓ ✡ ✩ 💢 and two Korean letters) are left out.

## Testing

`tests/unit/test_training_ocr_synthetic.py`: sources, text shortening, line breaks, each
drawing rule above, packs and both commands.


`tests/unit/test_training_ocr_clean.py`: symbol spelling, each verdict, decisions, resuming
after a cut at any byte, and both commands on a tiny export with a fake reader.

## Status

Done. The full run (2027-01-01) used 3 million blocks of drawing version 2; they are
in the pod volume's `2027-01-01-ocr-full-1/data/` and can be drawn again with `--count 3000000` and seed 0.
