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

Bring back only `best.pt` (or the ONNX file) and `metrics.jsonl`. The pod's
container disk may be wiped when the pod stops, so copy results off
before stopping it. Delete the Manga109 data on the pod when you're done.
