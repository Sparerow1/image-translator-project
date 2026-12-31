# OCR model training (D13)

## What it does

Trains our own OCR network on real Manga109 blocks and drawn ones
(`docs/features/ocr-training-data.md`). A developer tool: the app still uses MangaOCR only.

```bash
python -m training.ocr crops --split val      # real blocks → ~/datasets/manga109-ocr/crops-val
python -m training.ocr crops --split train    # about 3 minutes, 1.1 GB
python -m training.ocr train --run ../image-translator-runs/<name> --batch-size 24 \
    --steps 24000 --round-steps 1000 --val-blocks 2000
python -m training.ocr benchmark --batch-sizes 256 512 1024    # speed, memory, power
```

`--batch-size` is the **average** number of blocks per batch: small blocks come in large
batches and large ones in small batches, so every batch needs about the same GPU memory.
Trial 1 ran before this change, with exactly 24 per batch.

A run folder holds `config.json`, `metrics.jsonl`, `last.pt` and `best.pt` (fewest wrong
characters on the validation books). A stopped run goes on from `last.pt` and repeats exactly
what an uninterrupted one would have done.

## The network

ResNet-34's first three stages (ImageNet weights to start) look at the whole block in its own
shape, at twice the page size. Everything outside the block is kept at zero inside the ResNet,
so a block reads the same whatever it is batched with. Column numbers start at the block's
right edge, where vertical text starts. Batches are padded with white; four transformer layers relate the parts, and four more write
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

## Speed and the GPU

- Each log line in `metrics.jsonl` has `power_w` (mean) and `gpu_memory_gb` (most) since the
  last one, read with `nvidia-smi`.
- `benchmark` runs real training steps per batch size on 32 repeated batches (or new ones
  with `--from-loader`) and reports blocks/s, memory and power. A size that doesn't fit is
  reported and the rest carry on.
- 256 batches are planned at a time, so blocks of similar size share one: padding is about
  20 % (30-48 % before).
- On an RTX 4090: 1,350-1,700 blocks/s at batches of 192-448, the GPU busy 98 % of the time
  but at about 340 of 450 W: most steps (norms, small convolutions) wait for memory, not
  arithmetic. Larger batches used more memory and were no faster; 768 didn't fit in 24 GB.
- `torch.compile` hadn't finished after 8 minutes (every batch has another shape), so it
  isn't offered.

## Known limits

- In training, the batch norms still see the padding; only reading is fully independent
  of it.
- Checkpoints made before 2026-12-31 (trial 1) are refused: the input changed.

## Trial 1 (2026-12-30)

`../image-translator-runs/ocr-trial-1/`: 24,000 steps of 24 blocks on the RTX 3060, about
70 minutes; about 2.5 passes over the data. Errors on the 2,000 validation blocks it scored
while training (MangaOCR: 2.72 %):

| Step | 1,000 | 3,000 | 5,000 | 12,000 | 18,000 | 24,000 |
|---|---|---|---|---|---|---|
| Errors | 96.6 % | 36.5 % | 19.8 % | 7.1 % | 4.0 % | 3.3 % |

Still falling at the end: more training should help.

**All 17,090 validation blocks** (`val-readings.json` in the run folder):

| | Ours | MangaOCR |
|---|---|---|
| Character errors | 3.64 % | 2.62 % |
| Blocks without any error | 77.6 % | 87.1 % |
| Blocks more than half wrong | 1.5 % | 1.4 % |

- Behind MangaOCR on every one of the 11 books (1.8-6.0 % against 0.7-4.3 %).
- On the 237 blocks MangaOCR gets more than half wrong, ours gets 57 % of the characters
  wrong: no better on that hard text.
- The confidence works: the 5 % of blocks under 0.7 hold most errors (39 % wrong; the rest
  2.2 %). The app could flag those.
- MangaOCR was trained on Manga109-s, which may include some of these books, so its lead may be
  smaller on manga neither has seen.
- Reading speed: 17,090 blocks in 100 s on the RTX 3060.

## Hard text (2026-12-31)

The user's checked answers for 239 hard blocks (`../image-translator-runs/ocr-hard-text/`,
local only). Character errors:

| | MangaOCR | Trial 1 |
|---|---|---|
| All | 26.6 % | 25.7 % |
| Blocks without any error | 48 % | 33 % |
| Handwriting (56) | 41.6 % | 38.9 % |
| Titles (38) | 33.2 % | 44.2 % |
| White on dark (14) | 29.4 % | 36.0 % |
| Over art (7) | 3.2 % | 5.3 % |
| Manga109-labelled hard blocks (127) | 19.8 % | 17.5 % |

## Testing

`tests/unit/test_training_ocr_model.py`: vocabulary, scores, masks, step-by-step writing, sizes,
packs, crops, batches, exact resuming, a tiny network that learns to read two shapes, the
GPU check, padding-independent features, columns from the right, evenly heavy batches, the
benchmark and old checkpoints refused.
