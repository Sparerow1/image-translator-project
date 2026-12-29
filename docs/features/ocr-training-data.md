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

## Testing

`tests/unit/test_training_ocr_clean.py`: symbol spelling, each verdict, decisions, resuming
after a cut at any byte, and both commands on a tiny export with a fake reader.

## Status

Label cleaning is done for the training books. Next: synthetic text, then the model.
