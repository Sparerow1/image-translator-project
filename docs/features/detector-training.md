# Detector training (custom text detector, D10)

## What it does

Trains the project's own text detector on the data from
`docs/features/detector-training-data.md`. The detector finds text-block
**boxes** and a pixel **mask** of the letters on a manga page, the same two
outputs as CTD's `detect_with_mask`, so it can later replace CTD in the app.
The network is written from scratch with permissive libraries only (D3: no
CTD code, no Ultralytics).

Training runs on a rented GPU (RunPod, D10). The result is a checkpoint
(`best.pt`) and an ONNX file that runs in OpenCV's `cv2.dnn`, which the app
already uses. Nothing here ships with the app, and how weights reach users
is not decided yet.

## How to run it

```bash
pip install -e ".[train,train-data]"
python -m training.detection train --run runs/<name>          # resumes if stopped
python -m training.detection evaluate --checkpoint runs/<name>/best.pt --split testset
python -m training.detection export-onnx --checkpoint runs/<name>/best.pt --onnx detector.onnx
```

On RunPod: `training/README.md` ("Training on RunPod") and
`training/runpod/setup.sh`, which installs a current PyTorch in a venv,
the fonts and the 20,000 synthetic pages.

## How it works

1. **Network** (`model/network.py`): ResNet-34 (ImageNet weights, one grey
   channel) + feature pyramid. An anchor-free box head on strides 8/16/32
   predicts, at each grid point, "text here?", the distances to the box's
   four sides and a centerness. A U-Net-style head predicts the letter mask
   at full resolution.
2. **Targets** (`model/losses.py`): each box trains on one pyramid level, chosen
   by its short side (text columns are thin). Boxes too thin to cover a
   grid point still get one point. The mask loss skips grey `IGNORE`
   pixels, so boxes with untrustworthy auto masks still train boxes.
3. **Training pages** (`train/data.py`): real exported pages plus synthetic pages,
   rescaled at random (0.7–1.3 × the 1024-px inference size), cropped to
   768 px around text, with light brightness/contrast/blur noise. No flips.
4. **Loop** (`train/loop.py`): AdamW, warm-up then cosine decay, bf16 on GPU.
   After every epoch the validation books are scored ("How a round is
   picked"), `best.pt` keeps the best and `rounds/` keeps every round.
   `metrics.jsonl` logs losses and scores.
5. **Scores** (`evaluate/scores.py`): box precision/recall/F1 at IoU 0.5 and mask
   precision/recall/F1/IoU (ignoring grey pixels). `--split testset` scores
   only the 200 hand-checked pages the user approved.
6. **Export** (`model/onnx_export.py`): ONNX is accepted only if `cv2.dnn` gives
   the same outputs as PyTorch at several page sizes.

Reference: `docs/reference/training/detection.md`.

## Backbones and speed (since 2026-12-26)

- The network's backbone can be chosen with `--backbone`: ResNet-34 (all models
  so far) or RegNetX-3.2GF, for the comparison planned in
  `docs/spikes/2026-12-23-newer-backbone.md`. Results: "New
  ResNet-34 and RegNetX" below.
- `--compile` and `--fused` make steps faster without changing what is learned
  beyond rounding. Without them, ResNet-34 trains bit for bit as before.
- `benchmark` measures pages per second alone and side by side. How to use it:
  `training/README.md`, "Compare two backbones".
- Code: `model/network.py`, `train/loop.py`, `train/benchmark.py`
  (`docs/reference/training/detection.md`). Tests:
  `tests/unit/test_training_backbones_benchmark.py` and the end of
  `tests/integration/test_training_detector_train.py`.

On the local RTX 3060 (batch 2, crop 640): ResNet-34 22.7 pages/s plain, 25 fast;
RegNetX 15 plain, 17.5 fast. On a B300 (batch 32, crop 896) `fast` is 73 % faster for both:
434 and 273 pages/s. Settings to reuse: `training/README.md`, "Tested B300 setup".

### New ResNet-34 and RegNetX (2026-12-27)

Both trained the same way: ImageNet weights, det-v4 pages, 20 rounds, batch 64,
one seed. Each is judged by the round its validation score picked. **Inksight 4
stays the model (user); both are archived.**

| | Hard-case set (61): text left | art px/page | box recall | Val (2,384, hints): text left | art px/page | Synthetic hard val (600): text left | `erase_score` |
|---|---|---|---|---|---|---|---|
| New ResNet-34, round 16 | **15.7 %** | **3,011** | **0.757** | 0.96 % | **965** | **1.2 %** | **98.91** |
| Inksight 4 | 18.7 % | 3,698 | 0.731 | **0.93 %** | 1,269 | 2.5 % | 98.47 |
| RegNetX, round 18 | 20.7 % | 6,382 | 0.720 | 0.94 % | 1,005 | 2.8 % | 98.37 |
| CTD | 32.2 % | 3,137 | 0.596 | 0.97 % | 1,665 | 39.7 % | 93.80 (without the art limit) |

- **New ResNet-34 against RegNetX:** 5.0 points less text left on the hard-case set
  (95 % interval 0.3 to 9.5, resampling the pages) and half the erased art. RegNetX
  also trains slower: 68 min against 43.
- **New ResNet-34 against Inksight 4 is not settled:** 3.0 points less text left,
  interval from 8.0 less to 2.0 more; better on 23 pages, worse on 21. The user
  judged the gallery and prefers Inksight 4.
- RegNetX's erased art comes mostly from a few pages (99,892 px on one, where the
  other two trained models also erase over 80,000).
- The intervals cover the choice of pages, not training luck (one seed each).
- On ordinary pages all four leave about the same text; CTD erases the most art, just
  over the 1,600 px limit, which was set from 300 pages (1,573 there).
- The synthetic pages resemble the training pages, which favours our models over CTD.
- Local only, in `../image-translator-runs/backbones-2026-12-27/`: every round,
  metrics, `gallery-r16/`, `gallery-all/` (all four models), `bootstrap.txt`.

## Fine-tuning for missed text (det-v2)

det-v1 boxes text well but its mask skips handwritten notes, big titles and
decorated letters (e.g. `PrismHeart__088_L`: boxes found, mask ≈ 0). Cause:
Manga109 often leaves such text unboxed, the auto masks call everything
outside a box background, so training punished marking it. The fix set
(all options off by default, so det-v1 still reproduces):

1. **"Don't know" regions** (`train/hints.py`, `python -m training.detection
   hints`): det-v1 runs over the training pages; blocks it finds where
   Manga109 has no box become ignore regions: `IGNORE` in the mask and no
   score loss for the box head (positives never ignored). Blocks that are
   mostly a COO sound effect (`dataset/sfx.py`) stay background (dialogue only).
   They are not made into text labels, and CTD is not used (D10). Synthetic
   pages use their base page's regions.
2. **Hard pages**: pages where det-v1 marks < 60 % of the dark labelled ink
   are shown `--hard-repeat` times per epoch.
3. **Synthetic pages**: `--style-weight handwriting=3 --style-weight
   decorated=2 --big-text-prob 0.15`, two outlined OFL fonts, and drawn
   text kept off the ignore regions (`--hints`).
4. **Recall-leaning mask loss**: `--mask-pos-weight 2 --tversky-beta 0.7`
   (missed ink costs more than a slightly fat mask; the app grows the mask
   by 6–8 px before erasing anyway).
5. **Fine-tune**: `--init-from det-v1/best.pt` (weights only; resuming
   `last.pt` wins over it), ~10 epochs at a lower LR.
6. **Judged by missed text**: validation also logs `block_recall` and
   `mask_f1_1px`; `--select-by score_v2` picks `best.pt` by them.

On 300 real training pages, det-v1 hints gave ignore regions on 90 pages
(155 regions) and 4 hard pages. A sample of 40 regions was mostly real
unlabelled text (handwriting, titles, signs, chapter headings) with ~6 art
patches (rope, lace, crowds); for those the model is only no longer
punished. Commands: `training/README.md` ("Fine-tune for missed text").

## Fine-tuning for shouts, titles and odd letters (det-v3)

The erase check showed det-v2 still leaves ~1 % of the ink, about 3/4 of
it in whole blocks it never boxes: big shouts, titles, pattern-filled and
white-on-black letters, loose `!!`/`♡` marks. det-v3 fine-tunes det-v2 with
more of those in the synthetic pages (the det-v2 recipe otherwise):

1. **Hints from det-v2** (`hints --workers 6 --hard-recall 0.75
   --manga109 <annotations_COO for the training books>`), made on the pod
   this time: 6,503 pages with "don't know" regions (13,789 regions), 460
   hard pages.
2. **Synthetic pages** (`PRESET=det-v3` in `training/runpod/setup.sh`):
   shouts (15 %), titles with furigana and frames (10 %), big text (10 %),
   screentone/crosshatch-filled letters and white letters on dark panels.
   20,000 pages, 52,769 blocks.
3. **Train** from `det-v2/best.pt`, 10 epochs, same losses and
   `--select-by score_v2`.
4. **Judge by the erase check** (`erase-check`, `evaluate/erase_check.py`): ink left
   after the app's erase step and art erased by mistake, on all val pages.

Commands: `training/README.md` ("Fine-tune for shouts, titles and odd
letters (det-v3)").

## Status (2026-12-21)

- det-v3 trained on the B300 pod (PyTorch 2.16 + cu134): 10 epochs in
  ~21 min, ~2 min per epoch, 37,632 items per epoch. `best.pt` = epoch 5
  (`score_v2` 0.948; det-v2 0.955 on its run, the drop is mostly boxes
  on text Manga109 leaves unlabelled).
- Erase check on all 2,384 val pages (ink left / stray px per page):
  det-v2 1.06 % / 3,188; **det-v3 0.87 % / 3,569** (box threshold 0.3);
  det-v3 0.25: 0.81 % / 6,083; det-v3 last epoch: 0.92 % / 3,154; CTD
  0.83 % / 3,554. Ink in blocks never found fell 0.79 % → 0.55 %; ink the
  mask misses inside found boxes rose 0.27 % → 0.33 %. No threshold meets
  both CTD numbers.
- Gallery (local only): det-v3 fixes several pages (`PrismHeart__088_L`
  24 % → 12 % left) but is worse on big titles where its mask is partial
  (`BurariTessenTorimonocho__056_R`, `AkkeraKanjinchou__038_R`): det-v2
  had no mask there, so the app erased the whole box.
- Checkpoints in `../image-translator-runs/det-v3/` (best.pt
  sha256 `52f83102…46be9c`; never commit).

## Status (2026-12-20)

- Code done and QA-passed (two QA rounds: per-epoch crops and thin-box
  targets were fixed).
- RunPod B300: train/val data uploaded (test books stay local), 20,000
  synthetic pages generated on the pod, smoke runs passed.
- The pod image's PyTorch 2.8 has no kernels for the B300 (sm_103) and
  trained at ~21 pages/s; PyTorch 2.14 + CUDA 13 and channels-last give
  ~178 pages/s (about 3.5 min per epoch).
- First full run `det-v1` (30 epochs, batch 32) finished 2026-12-20 in
  ~2 h: best epoch 23, val score 0.8461 (box P/R/F1 0.934/0.983/0.957,
  mask P/R/F1 0.707/0.765/0.735). Scores levelled off from about epoch 9.
  Not yet scored on the hand-checked test pages or against CTD.
- Since then the loss runs per batch with targets made in the DataLoader
  workers: ~1.6× faster steps for the next run (the GPU was waiting on the
  per-image loss).
- det-v1 vs CTD on the full val split: see `docs/PROGRESS.md` (ours wins
  boxes and erases less art; CTD leaves less ink behind).
- det-v2 code (fixes above) done and QA-passed (second round, after a test
  that never checked a region was fixed). The run itself is next, on a new
  pod.

## Test-set results: round 6 vs CTD (2026-12-25)

All 200 approved test pages (11 books never trained on), both detectors through
`cv2.dnn` on CPU at their default settings. Brackets: 95 % range of the
difference when whole books are resampled.

| | det-v4 round 6 | CTD | Difference |
|---|---|---|---|
| Box F1 (IoU 0.5) | **0.944** | 0.838 | +0.106 [0.044, 0.180] |
| Box recall / precision | **0.985 / 0.907** | 0.817 / 0.860 | |
| Boxes that join two or more labels | **2** | 128 (265 of 1,635 labels) | |
| OCR character error per labelled block | **4.2 %** | 21.4 % | -17.3 [-27.3, -8.8] |
| Page characters found, ignoring order | **97.6 %** | 95.9 % | +1.7 [0.3, 3.3] |
| Text left after erasing | 2.26 % | 2.50 % | -0.24 [-1.27, 0.74]: a tie |
| Erased outside labels, px/page | 2,782 | **1,231** | +1,552 [-3, 3,581] |
| CPU time per page (median, 20 pages) | **1.2 s** | 1.7 s | |

- **Scoring rules, fixed before the run:** the 5 broad-paint pages count for
  boxes and OCR only; painted text with no Manga109 box is `IGNORE`, and an
  unmatched box holding mostly such text is excused. No detector hints are used.
- **OCR:** MangaOCR on each detector's boxes, letters and digits only. On the
  labelled boxes themselves it makes 3.6 % errors. CTD's high number is mostly
  neighbouring bubbles joined into one box: the text is read, but as one block.
  On the blocks both detectors read, the error is 3.6 % vs 4.8 %.
- **Round 6's weak spot: boxes with no letters marked.** The app erases such a
  box whole (`MIN_MASK_PIXELS` in `build_restoration_mask`). Round 6 has 30 of
  them on 26 pages, and only 6 match a label; the rest are a patterned dress,
  sound effects or an unlabelled cover title. Not erasing them would give 903
  px/page and 2.51 % text left (CTD 1,210 and 2.57 %). This was tried after
  seeing the results, so check it on the validation pages before using it.
- **The fix holds on validation (2026-12-26).** Dropping round 6's boxes with no
  marked letters, on all 2,384 val pages (hints used): erased outside labels
  1,269 -> 458 px/page, text left 0.93 % -> 1.02 %. On the 600 synthetic hard
  pages: 485 -> 289 px/page, 2.52 % -> 2.55 %. Of the 382 + 75 boxes dropped,
  33 + 14 match a label; those blocks would stay untranslated. CTD hardly
  changes (300 val pages: 1,573 -> 1,508 px/page), so the rule belongs in
  round 6's detector, not in the app's erase step: there, boxes the user draws
  by hand must still be erased whole. In the app since 2026-12-26 as
  **Inksight 4** (`docs/features/detection-crop-furigana.md`).
- **Text left rests on a few pages:** one page (`BurariTessenTorimonocho__048_L`,
  big brush lettering) holds 46 % of round 6's leftovers, and one other page 31 %
  of CTD's. With the 5 broad-paint pages included it is 4.03 % vs 3.53 %.
- Scripts, per-page numbers and overlays (local only):
  `../image-translator-runs/det-v4/test-vs-ctd-2026-12-25/`.

## Tests

- `tests/unit/test_training_detector_model.py`: shapes, target assignment
  (levels, smallest box, thin/tiny boxes), losses (IGNORE skipped, loss
  falls), decoding/NMS, page preparation, LR schedule, open-file limit.
- `tests/unit/test_training_detector_data_eval.py`: crops keep boxes and
  masks aligned, padding, dropped boxes, new crops each epoch, matching and
  scores, one OpenCV thread per worker.
- `tests/integration/test_training_detector_train.py`: tiny CPU training on
  the fake Manga109 export with resume; synthetic pages used; synthetic
  output identical with several workers; CLI train → evaluate (val and
  approved test pages) → export-onnx with the `cv2.dnn` check; det-v2 path
  through the CLI (hints with a COO file → hints-aware synthetic pages →
  fine-tune with every new option); `init_from` loads/refuses weights and
  is ignored on resume; `select_by score_v2`.
- `tests/unit/test_training_hints.py`: ignore regions (labels, sound
  effects, tiny boxes, padding), ink recall and hard pages, hints file,
  `paint_ignore`, base page ids, hard-page repeat, regions moved with the
  crop, dataset ignore mask/points, COO parsing from folder and zip.
- det-v3: `tests/unit/test_training_synthetic_v3.py` (pattern styles,
  panel letters only as `TEXT`, loose marks, furigana above, shouts,
  framed titles, zero-weight styles unchanged, `fill_weights`);
  `tests/unit/test_training_erase_check.py` (ink left inside/outside boxes
  with literal counts, pinned `GROW_PX`/`LABEL_PAD`, stray rules);
  `test_det_v3_tools_end_to_end` in the integration file (hints and erase
  check give the same results with 1 and 2 workers on non-trivial output,
  synthetic CLI with the new flags, bad `--fill-weight` exits 2).
- `tests/unit/test_training_missed_text.py`: ignore points and their
  score loss, default mask loss = old BCE + Dice, recall-leaning losses,
  `mask_f1_1px`, `block_recall`, `score_v2`, font styles and weights,
  avoid regions, big text.

## Partial-mask rule (erase check, 2026-12-21)

An app-side idea, measured before any app change: in a box where the
mask covers less than a share `ratio` of the box's dark pixels (grey ≤
`dark_level`), erase all of those dark pixels, not just the mask.
`erase-check --partial-ratio … --dark-level …` scores several settings
from one prediction per page, and `--ctd` scores CTD the same way
(`evaluate/erase_check.py`).

All 2,384 val pages, box threshold 0.3 (ink left / art erased per page):

| Detector | Rule off | ratio 0.2, dark 120 | ratio 0.5, dark 120 | ratio 0.8, dark 170 |
|---|---|---|---|---|
| det-v1 | 1.84 % / 1,803 | 1.63 % / 1,970 | 1.41 % / 2,112 | 1.29 % / 2,262 |
| det-v2 | 1.06 % / 3,188 | 0.99 % / 3,485 | 0.93 % / 3,742 | 0.85 % / 4,041 |
| **det-v3** | 0.87 % / 3,569 | **0.82 % / 3,990** | 0.73 % / 4,303 | 0.59 % / 4,725 |
| CTD | 0.83 % / 3,554 | 0.83 % / 3,794 | 0.82 % / 4,458 | 0.75 % / 5,124 |

- det-v3 + rule at 0.2/120 leaves less ink than CTD (0.82 % vs 0.83 %) but
  erases ~12 % more art; no setting beats CTD on both numbers. It is a
  much better trade than a lower box threshold (det-v3 0.27: 0.83 % /
  4,965).
- With the rule on both, det-v3 leaves less ink than CTD for the same art
  erased (e.g. 0.79 % / 4,204 vs 0.83 % / 4,141).
- The rule hardly helps CTD: its mask is wide and already covers the ink.
  If adopted, it should apply to our detector only.
- It only reaches ink inside boxes; det-v3's ink in blocks it never finds
  (0.55 %) stays. A higher box threshold makes that worse (0.35: 1.08 %
  ink left).
- Dark level 120 vs 170 changes little; 120 erases a bit less art.
- Gallery (local only, `../image-translator-runs/det-v3/gallery-rule/`, all four detectors
  with and without the rule at 0.2/120, 80 pages): the rule changed 3 of
  35 test pages for det-v3 and fixed `BurariTessenTorimonocho__056_R`
  (48 % → 0 % ink left), but not `AkkeraKanjinchou__038_R` (37 %; its
  mask covers more than 20 % of the dark pixels).

## How a round is picked (since 2026-12-25)

```bash
D=~/datasets/manga109-detector
# Once: hints and hard pages for the validation books (made 2026-12-25).
python -m training.detection hints --split val --checkpoint <det-v3 best.pt> \
    --manga109 <release> --hints $D/hints-det-v3-val.jsonl --device cuda --workers 4
python -m training.detection synthetic --split val --count 600 --seed 7001 --recipe det-v4 \
    --skip-unlabelled-ends --hints $D/hints-det-v3-val.jsonl
# Score saved rounds the way training does:
python -m training.detection validate --checkpoints RUN/rounds/*.pt \
    --hints $D/hints-det-v3-val.jsonl --device cuda --workers 3
```

- **`erase_score`** = 100 minus the text left after the app's erase step, as the
  geometric mean of the real val pages (all 2,384) and 600 synthetic hard pages
  drawn on the same books. The 61 hand-checked hard pages are not used, so they
  stay the final test.
- **Erased art is a limit, not part of the score:** a round over CTD's level
  ranks below every round within it (1,600 px per page with hints, 3,550
  without). CTD: 1,573 with hints on 300 pages; round 6: 1,269 on all pages.
- **Hints** excuse text Manga109 never labelled. They come from det-v3, so
  det-v3's own false alarms on these pages are excused too.

Checked on the six saved det-v4 rounds:

| Round | Hard-case set: text left | Real val | Hard val | `erase_score` | `score_v2` (old) |
|---|---|---|---|---|---|
| 2 | 26.3 % | 1.10 % | 3.17 % | 98.14 | **0.9430** |
| **6** | **18.7 %** | **0.93 %** | 2.52 % | **98.47** | 0.9378 |
| 7 | 22.0 % | 1.16 % | 2.38 % | 98.34 | 0.9399 |
| 8 | 20.9 % | 1.06 % | 2.39 % | 98.41 | 0.9395 |
| 9 | 23.9 % | 1.17 % | 2.40 % | 98.32 | 0.9423 |
| 10 | 22.5 % | 1.18 % | **2.32 %** | 98.35 | 0.9404 |

- Rank correlation with the hard-case set: `erase_score` +0.94, `score_v2` -1.00
  (exactly reversed). Only six rounds of one run, so check it on the next run.
- **Close rounds stay uncertain.** Resampling the pages (from a 596-page sample
  of real pages) picks round 6 57 % of the time, round 10 39 %, round 2 never.
  Compare the top rounds on the hard-case set and in a gallery.
- The hard val pages look like the training pages, so they favour later rounds;
  that is why they count only half.
- Per-page numbers and scripts (local):
  `../image-translator-runs/det-v4/validation-2026-12-25/`.

## Hard-case set results (2026-12-22)

The 61 approved hard pages, app settings (box threshold 0.3 for det-v3),
partial-mask rule off:

| | det-v3 | CTD |
|---|---|---|
| Text left (`text_left_pct`, all letters) | **25.6 %** | 32.1 % |
| – outside every box | 17.2 % | 31.2 % |
| – inside a box (mask missed it) | 8.4 % | **0.8 %** |
| Dark ink left (`ink_left_pct`) | **24.8 %** | 30.4 % |
| Box recall / precision | **0.720 / 0.750** | 0.596 / 0.733 |
| Art erased per page | 4,600 px | **3,137 px** |

- **Labels trimmed afterwards (2026-12-22):** 28 brush blobs on 8 pages no
  longer cover blank paper. Re-scored: text left det-v3 25.64 %, CTD
  32.15 %; art erased 4,613 / 3,137 px; boxes unchanged. Compare det-v4 with
  these (`runs/det-v3/erase/hardset-*-trimmed-labels.json`).
- det-v3 leaves less text on 36 pages, CTD on 17, 8 tie. On the ordinary
  val pages both leave under 1 % of the ink.
- det-v3 finds more blocks, but its mask often covers only part of big
  lettering (`BurariTessenTorimonocho__110_R`: 42,049 px left vs CTD's
  1,346). CTD misses whole blocks but masks the ones it finds well.
- `MemorySeijin__063_R` alone explains most of det-v3's extra erased art
  (91,392 px): a box with no mask around a hand-drawn shout (SFX, not
  labelled) is erased whole. Without that page: 3,153 vs 3,141 px per page.
- det-v3 mask scores: strict F1 0.610, 1-px-tolerant 0.727, block recall
  0.731.

## det-v4 results (2026-12-23)

Trained on the pod with `PRESET=det-v4`: 10 rounds in 30 minutes on a B300,
36 GB of GPU memory. Text left after the app's erase step (letter ink; lower is
better), art erased by mistake, and boxes found:

| Checkpoint | Hard set (61): text left | art px/page | box recall | Val (2,384): text left | art px/page | box precision |
|---|---|---|---|---|---|---|
| CTD | 32.2 % | 3,137 | 0.60 | - | - | - |
| det-v3 | 25.6 % | 4,612 | 0.720 | 1.12 % | 3,569 | 0.895 |
| det-v4 round 2 (`best.pt`) | 26.3 % | 2,459 | 0.719 | 1.10 % | 2,759 | 0.890 |
| **det-v4 round 6** | **18.7 %** | 3,698 | 0.731 | **0.93 %** | 3,369 | 0.879 |
| det-v4 round 7 | 22.0 % | 3,468 | 0.728 | 1.16 % | 2,969 | 0.885 |
| det-v4 round 8 | 20.9 % | 4,090 | 0.728 | 1.06 % | 3,225 | 0.883 |
| det-v4 round 9 | 23.9 % | 3,310 | 0.724 | 1.17 % | 2,770 | 0.890 |
| det-v4 round 10 | 22.5 % | 3,628 | 0.731 | 1.18 % | 3,016 | 0.886 |

- **Round 6 is the recommended checkpoint.** `best.pt` is round 2, picked by
  `score_v2` on 300 ordinary val pages, and is no better than det-v3 on hard
  text. Since fixed: "How a round is picked". The user confirmed round 6 on
  2026-12-25.
- Hard-set mask (round 6 vs det-v3): 1-px-tolerant F1 0.864 vs 0.729, blocks
  found 86 % vs 73 %.
- How sure: resampling the 61 pages puts round 6's gain over det-v3 between 0.7 and
  15 points (dark ink). 24 pages improve by over 2 points, 15 get worse. The
  round was picked on these same pages, so the true gain may be a bit smaller;
  the val pages agree on the choice.
- Better: `LoveHina_vol14__000_L`, `MemorySeijin__101_R`, `ParaisoRoad__003_L`
  (big titles, printed text). Worse: `PrismHeart__000_L` (big brush title half
  erased, det-v3 got all of it), `samples__132` (white column on black missed).
- Rounds 1, 3, 4 and 5 were overwritten (training keeps `best.pt` and `last.pt`).
- Local only: `../image-translator-runs/det-v4/rounds/`, gallery
  `../image-translator-runs/det-v4-gallery/index.html`; scores in
  `~/datasets/manga109-detector/runs/det-v4/scores/`.

## Known limits

- The test set's known flaws (D10 "Open") must be settled before the
  CTD comparison.
- A fallback point outside a very thin box can't produce the exact box
  (distances are never negative); it trains toward the nearest it can.
- The app does not load this detector yet (a `cv2.dnn` provider is a later
  step).
- A partial mask is worse than none for the erase step: the app erases a
  box whole only when its mask has < 8 pixels, so a mask covering part of
  a big title leaves the rest (det-v3 gallery). The partial-mask rule
  (below) fixes the worst such page but not all; it is not in the app.
- Ignore regions come from det-v1, which still misses some handwriting:
  that text stays "background" in training. A det-v2 hints pass could
  find more.
