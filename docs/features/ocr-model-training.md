# OCR model training (D13)

## What it does

Trains our own OCR network on real Manga109 blocks and drawn ones
(`docs/features/ocr-training-data.md`). A developer tool: the app still uses MangaOCR only, though our
model now reads better (see "Full run").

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

## Full run (2027-01-01): beats MangaOCR

`../image-translator-runs/ocr-full-1/` (weights, readings, scoring scripts): 40,000 steps of
512 blocks on a B300, learning rate 8e-4, half real blocks (126,459) and half drawn (3 million,
drawing version 2). 1 h 34 min. The last checkpoint is the best.

Character errors:

| | Blocks scored | Ours | MangaOCR |
|---|---|---|---|
| **200 test pages** (never used in training) | 1,592 | **1.99 %** | 3.59 % |
| **Hard text** (the user's checked answers) | 239 | **11.4 %** | 26.6 % |
| All validation blocks | 16,634 | 1.03 % | 2.62 % |

- Blocks without any error: 89.3 % against 82.9 % (test), 59 % against 48 % (hard text),
  93.6 % against 87.1 % (validation).
- The lead is larger than chance (95 % range over blocks): 1.1-2.1 points on the test pages,
  10-20 on the hard text.
- Ahead on each of the 11 test and 11 validation books. Closest: TetsuSan, 0.7 % against 0.8 %.
- Hard text by kind (ours / MangaOCR): handwriting 21.4 / 41.6 %, titles 10.6 / 33.2 %, white on
  dark 17.6 / 29.4 %, over art 2.1 / 3.2 % (7 blocks), labelled hard blocks 7.1 / 19.8 %.
- **Still weak:** messy handwriting, where it can also invent text.
- **Characters it can't write** are rare: 4 of 18,916 on the test pages, 15 of 3,348 in the hard
  text (12 of them `〇`, then 螢).
- **Confidence works:** the 3.1 % of validation blocks under 0.9 have 20 % errors, the rest 0.5 %.
- MangaOCR's readings are the earlier ones, not read again. Test crops use the same boxes.

Errors on 3,905 validation blocks while training:

| Step | 2,000 | 6,000 | 10,000 | 20,000 | 30,000 | 32,000 | 40,000 |
|---|---|---|---|---|---|---|---|
| Errors | 5.58 % | 2.35 % | 1.89 % | 1.30 % | 1.18 % | 1.06 % | 1.04 % |

Level from step 32,000 on, with the learning rate close to zero.

### B300 settings (measured, torch 2.16 + CUDA 13.2)

| Average batch | Steps/s | Power | GPU memory |
|---|---|---|---|
| 256 | 14.36 | 621 W | 15 GB |
| **512** | **7.62** | 660 W | 28 GB |
| 1,024 | 3.70 | 677 W | 57 GB |
| 2,048 | 1.73 | 667 W | 116 GB |
| 3,072 | 1.09 | 662 W | 183 GB |

- About 3,300-3,900 blocks/s at any size. Compare steps/s times the average batch: the
  benchmark's own `blocks_per_s` depends on how many blocks its 32 batches happen to hold.
- `--workers 34` on a pod allowing about 36 CPU threads kept up (7.37 steps/s with loading).
- Drawing 3 million blocks took 12.5 minutes with `--workers 36`: about 4,000 a second, 18 GB.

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

## Into the app

```bash
python -m training.ocr export --run ../image-translator-runs/ocr-full-1 --onnx FILE
```

Writes one ONNX file and compares it with PyTorch on 300 validation blocks (`--blocks`): same
text, confidence within 0.001. A new file needs its name, size and SHA-256 in
`image_translator/providers/weights.py`. In the app: `docs/features/ocr.md`.

## Testing

`tests/unit/test_training_ocr_model.py`: vocabulary, scores, masks, step-by-step writing, sizes,
packs, crops, batches, exact resuming, a tiny network that learns to read two shapes, the
GPU check, padding-independent features, columns from the right, evenly heavy batches, the
benchmark, old checkpoints refused, and the ONNX export.
