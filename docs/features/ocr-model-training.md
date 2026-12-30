# OCR model training (D13)

## What it does

Trains our own OCR network on real Manga109 blocks and drawn ones
(`docs/features/ocr-training-data.md`). A developer tool: the app still uses MangaOCR only.

```bash
python -m training.ocr crops --split val      # real blocks → ~/datasets/manga109-ocr/crops-val
python -m training.ocr crops --split train    # about 3 minutes, 1.1 GB
python -m training.ocr train --run ../image-translator-runs/<name> --batch-size 24 \
    --steps 24000 --round-steps 1000 --val-blocks 2000
```

A run folder holds `config.json`, `metrics.jsonl`, `last.pt` and `best.pt` (fewest wrong
characters on the validation books). A stopped run goes on from `last.pt` and repeats exactly
what an uninterrupted one would have done.

## The network

ResNet-34's first three stages (ImageNet weights to start) look at the whole block in its own
shape, at twice the page size; four transformer layers relate the parts, and four more write
the text one character at a time. 26 million weights (MangaOCR: 111 million). It can write
the 3,512 characters of the text collection. Each reading comes with a confidence.

## Training

- Half real blocks, half drawn; the real blocks' box edges move by a few pixels, all blocks
  are stretched, turned, re-toned, blurred or made noisy a little.
- 10 % of the letters written so far are hidden, so the network must look at the picture
  rather than guess from the sentence.
- AdamW, warm-up then cosine decay, bf16 on the GPU.
- **Scored** like MangaOCR: letters and digits only, a block counting at most as fully wrong,
  on the 11 validation books (never trained on). MangaOCR: 2.62 % on all 17,090 validation
  blocks, 2.72 % on the 2,000 the trial scores.

## On the RTX 3060 laptop GPU (6 GB)

- `--device cuda` is the NVIDIA card; without one, training stops with an error instead of
  running on the CPU. The log names the card.
- Batch 24, about 170 blocks/s. Batch 32 used 5.2 GB and once crashed the WSL GPU driver
  ("device not ready"): Windows needs some of the card's memory.
- `expandable_segments` is set by the command: without it, memory was too scattered and
  training slowed tenfold.

## Known limits

- The padding around a small block in a batch changes its reading slightly (through the
  convolutions), and batches are still about a third padding.
- Column positions count from the left, though vertical text starts at the right.

Both are to look at before the full run.

## Trial 1 (2026-12-30, in progress)

`../image-translator-runs/ocr-trial-1/`, 24,000 steps of 24 blocks on the RTX 3060.
Character errors on the 2,000 validation blocks (MangaOCR: 2.72 %):

| Step | 1,000 | 2,000 | 3,000 | 4,000 | 5,000 |
|---|---|---|---|---|---|
| Errors | 96.6 % | 54.5 % | 36.5 % | 24.1 % | 19.8 % |

## Testing

`tests/unit/test_training_ocr_model.py`: vocabulary, scores, masks, step-by-step writing, sizes,
packs, crops, batches, exact resuming, a tiny network that learns to read two shapes, and the
GPU check.
