# `training/`: the project's own models (D9, D10)

Not part of the app: nothing here is packaged or shipped. Datasets,
generated data, fonts and checkpoints are **never committed**. Manga109 is
academic-only and must not be shared.

## Text detector data (`training/detection/`)

```bash
pip install -e ".[train-data]"
python -m training.detection export --manga109 <Manga109 folder>
python -m training.detection fonts
python -m training.detection synthetic --count 20000
python -m training.detection testset
python -m training.detection review
python -m training.detection hardset --pages ids.json --images <page images>  # hard cases
python -m training.detection review --set hardset
```

Output goes to `~/datasets/manga109-detector`. See
`docs/features/detector-training-data.md` for what each step does and
`docs/reference/training/detection.md` for the code.

## Training the detector

```bash
pip install -e ".[train,train-data]"
python -m training.detection train --run runs/<name> [--epochs 30] [--batch-size 16]
python -m training.detection evaluate --checkpoint runs/<name>/best.pt --split val
python -m training.detection evaluate --checkpoint runs/<name>/best.pt --split testset
python -m training.detection export-onnx --checkpoint runs/<name>/best.pt --onnx detector.onnx
```

On the dev machine, finished checkpoints and galleries live in
`../image-translator-runs/` (next to the repo), not in
`~/datasets/manga109-detector/runs/`; the `runs/det-v*` paths below are where
the pod expects them.

A run resumes from `runs/<name>/last.pt` if it exists. `--limit-train N`
makes a quick smoke run.

### Training on RunPod

From your machine, copy the code and the exported data. Copy only `train`
and `val`; the test books stay local.

```bash
rsync -a --exclude .git --exclude 'Manga109*' --exclude samples ./ root@<pod>:/root/image-translator-project/
rsync -a ~/datasets/manga109-detector/splits.json root@<pod>:/root/datasets/manga109-detector/
rsync -a ~/datasets/manga109-detector/manga109/{train,val,summary.json} \
    root@<pod>:/root/datasets/manga109-detector/manga109/
```

On the pod, from `/root/image-translator-project`:

```bash
bash training/runpod/setup.sh       # venv with a current PyTorch, fonts, 20k synthetic pages
~/venv/bin/python -m training.detection train --run runs/<name> --batch-size 32 --workers 32
```

### Compare two backbones

`--backbone` picks the network: `resnet34` (default) or `regnet_x_3_2gf`. For a
fair comparison both start from ImageNet weights with the same data, batch
size, learning rate and rounds, so leave out `--init-from`. Prepare the pod as
for det-v4 below (its `setup.sh` line, with `VAL_HINTS`), then find the fastest
setup before training:

```bash
PY=~/venv/bin/python; R=~/speed.jsonl
$PY -m training.detection benchmark --backbones resnet34 --batch-sizes 32 \
    --variants plain fused compile fast --results $R          # which settings help
$PY -m training.detection benchmark --batch-sizes 32 64 128 --variants fast \
    --together --results $R                                   # batch size; side by side
$PY -m training.detection benchmark --batch-sizes 64 --variants fast --together \
    --from-loader --seconds 60 --results $R                   # can the CPU keep up?
```

- Judge by pages per second, not watts. A setup that needs too much GPU memory
  is reported as failed and the rest carry on. det-v4 used 36 GB at batch 32, so
  two models at batch 128 may not fit in a B300.
- Side by side is worth it if both models finish sooner than one after the
  other, `pages / speed alone` added up. Don't compare the total with one
  model's speed: RegNetX is slower than ResNet-34.
- If side by side is not faster, NVIDIA's MPS (`nvidia-cuda-mps-control -d`,
  stopped with `echo quit | nvidia-cuda-mps-control`) may help. Not tried here,
  and some pods don't allow it.
- A larger batch means fewer, larger steps, so it changes how the model learns
  and needs its own learning rate (det-v1: 1e-3 at batch 32).

Train with the winning settings, adding `--compile --fused` for `fast`, and one
run folder per backbone.

### Fine-tune for missed text (det-v2)

det-v1 learned to skip handwritten notes and titles, because Manga109 often
leaves them unboxed and the labels call them background. Make *hints* from
det-v1 on your machine (no Manga109 page leaves it; only boxes are written):

```bash
python -m training.detection hints --checkpoint ~/datasets/manga109-detector/runs/det-v1/best.pt \
    --manga109 <Manga109 release folder or .zip> --device cuda \
    --hints ~/datasets/manga109-detector/hints-det-v1.jsonl
```

Copy the hints file and `det-v1/best.pt` to the pod with the data (not an
old `synthetic/` folder: the setup rebuilds synthetic pages with the hints
and stops if old ones are there). Resuming a run keeps its `last.pt` and
ignores `--init-from`; keep `--select-by` the same when resuming. Then:

```bash
HINTS=$HOME/datasets/manga109-detector/hints-det-v1.jsonl bash training/runpod/setup.sh
~/venv/bin/python -m training.detection train --run runs/det-v2 --batch-size 32 --workers 32 \
    --epochs 10 --lr 3e-4 --warmup-steps 200 \
    --init-from ~/datasets/manga109-detector/runs/det-v1/best.pt \
    --hints ~/datasets/manga109-detector/hints-det-v1.jsonl --hard-repeat 3 \
    --mask-pos-weight 2 --tversky-beta 0.7 --select-by score_v2
```

### Fine-tune for shouts, titles and odd letters (det-v3)

det-v2 still leaves about 1 % of the ink after the app's erase step, mostly
in whole blocks it never boxes: big shouts, titles, pattern-filled and
white-on-black letters, loose `!!` marks. det-v3 starts from det-v2 and
adds those to the synthetic pages. Everything runs on the pod; copy the
train/val data, `det-v2/best.pt` and the code (no test books, no old
`synthetic/` folder). `--manga109` needs only `annotations_COO/` for the
training books.

```bash
PY=~/venv/bin/python; D=~/datasets/manga109-detector
$PY -m training.detection hints --checkpoint $D/runs/det-v2/best.pt --device cuda --workers 6 \
    --manga109 <folder with annotations_COO> --hard-recall 0.75 --hints $D/hints-det-v2.jsonl
PRESET=det-v3 HINTS=$D/hints-det-v2.jsonl bash training/runpod/setup.sh
$PY -m training.detection train --run $D/runs/det-v3 --batch-size 32 --workers 16 \
    --epochs 10 --lr 3e-4 --warmup-steps 200 --init-from $D/runs/det-v2/best.pt \
    --hints $D/hints-det-v2.jsonl --hard-repeat 3 \
    --mask-pos-weight 2 --tversky-beta 0.7 --select-by score_v2
```

Judge it with the erase check (same numbers as the det-v2 vs CTD
comparison; the goal was ink left at or below CTD's 0.83 % with no more
than ~3,550 erased art pixels per page):

```bash
$PY -m training.detection erase-check --checkpoint $D/runs/det-v3/best.pt --device cuda \
    --workers 12 [--box-threshold 0.3]
```

Result (2026-12-21, all 2,384 val pages): det-v3 leaves 0.87 % of the ink
with 3,569 erased art pixels per page (det-v2 1.06 % / 3,188, CTD 0.83 % /
3,554). The whole run (hints 2 min, synthetic pages 1 min, training
21 min, erase checks 2 min) took under half an hour on a B300.

The erase check also scores CTD (`--ctd`, CPU, ~7.5 min with 13 workers)
and the partial-mask rule (fill a box's dark pixels when its mask covers
less than RATIO of them; several settings in one run):

```bash
$PY -m training.detection erase-check --checkpoint $D/runs/det-v3/best.pt --device cuda \
    --workers 12 --partial-ratio 0 0.2 0.5 --dark-level 120 170
$PY -m training.detection erase-check --ctd --workers 13 --partial-ratio 0 0.2 0.5
```

### Fine-tune for hard text (det-v4)

det-v3 misses big title letters, pen-written notes and, surprisingly, plain
printed text outside the story (captions, contents pages). det-v4 starts from
det-v3; its recipe is in `training/detection/synthetic/recipes.py`. Copy to
the pod: the code, `splits.json`, `manga109/{train,val}`, `hints-det-v3.jsonl` and
`runs/det-v3/best.pt` (no test books, no `hardset/`, no old `synthetic/`).

```bash
D=~/datasets/manga109-detector
PRESET=det-v4 HINTS=$D/hints-det-v3.jsonl bash training/runpod/setup.sh
```

Also copy `hints-det-v3-val.jsonl` and add `VAL_HINTS=$D/hints-det-v3-val.jsonl`
to that line: validation then doesn't punish text Manga109 never labelled. The
setup draws 600 hard validation pages too, and `best.pt` follows `erase_score`
(`docs/features/detector-training.md`, "How a round is picked").

The setup makes 26,000 pages and prints the full training command. Keep its
`--skip-unlabelled-ends`: without it the 665 unlabelled cover, contents and
publisher pages come back. Copy `runs/det-v4/rounds/` and `metrics.jsonl` home and
score them there on `--split hardset` (`erase-check`, `evaluate`) and on val,
against det-v3 and CTD.

Bring back only the checkpoints (or the ONNX file) and `metrics.jsonl`. The pod's
container disk may be wiped when the pod stops, so copy results off
before stopping it. Delete the Manga109 data on the pod when you're done.
