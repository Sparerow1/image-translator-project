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
