#!/usr/bin/env bash
# Prepare a RunPod GPU pod for detector training (D10).
#
# Run on the pod, from the repo root, after the exported data has been
# copied to $DATA (see training/README.md, "Training on RunPod"):
#
#   bash training/runpod/setup.sh            # venv, fonts, 20k synthetic pages
#   SYNTHETIC=0 bash training/runpod/setup.sh  # venv and fonts only
#   HINTS=$DATA/hints-det-v1.jsonl bash training/runpod/setup.sh
#       # det-v2: synthetic pages keep off unlabelled text, more handwriting,
#       # some big titles (SYNTHETIC_ARGS overrides those options)
#   PRESET=det-v3 HINTS=$DATA/hints-det-v2.jsonl bash training/runpod/setup.sh
#       # det-v3: also shouts, titles, pattern-filled and white-on-black
#       # letters (see training/README.md)
#   PRESET=det-v4 HINTS=$DATA/hints-det-v3.jsonl bash training/runpod/setup.sh
#       # det-v4: 26k pages with notes, large lettering, printed paragraphs
#       # and side text
#
# VAL_HINTS=$DATA/hints-det-v3-val.jsonl (made with `hints --split val`) keeps
# validation from punishing text Manga109 never labelled.
#
# Safe to re-run: existing venv and synthetic pages are kept. Manga109 data
# must stay on the pod (academic licence): never copy it anywhere else.
set -euo pipefail

DATA="${DATA:-$HOME/datasets/manga109-detector}"
HINTS="${HINTS:-}"
VAL_HINTS="${VAL_HINTS:-}"
PRESET="${PRESET:-det-v2}"
pages=20000
case "$PRESET" in
    det-v2) preset_args="--style-weight handwriting=3 --style-weight decorated=2 --big-text-prob 0.15" ;;
    det-v3) preset_args="--style-weight handwriting=3 --style-weight decorated=2 --big-text-prob 0.1 \
--shout-prob 0.15 --title-prob 0.1 --fill-weight screentone=0.08 --fill-weight crosshatch=0.05 \
--fill-weight panel=0.08" ;;
    det-v4) preset_args="--recipe det-v4 --skip-unlabelled-ends"; pages=26000
        if [ -z "$HINTS" ]; then
            echo "PRESET=det-v4 needs HINTS (hints-det-v3.jsonl)" >&2; exit 1
        fi ;;
    *) echo "Unknown PRESET: $PRESET (det-v2, det-v3 or det-v4)" >&2; exit 1 ;;
esac
SYNTHETIC="${SYNTHETIC:-$pages}"
SYNTHETIC_ARGS="${SYNTHETIC_ARGS:-$preset_args}"
WORKERS="${WORKERS:-$(( $(nproc) > 2 ? $(nproc) - 2 : 1 ))}"

# cu132 builds were the fastest on a B300 (2026-12-20); check newer ones first.
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu132}"
VENV="${VENV:-$HOME/venv}"

# A fresh PyTorch in its own venv: pod images can ship a PyTorch older than
# the GPU (torch 2.8 on a B300 ran ~15x slower than torch 2.14 + CUDA 13).
if [ ! -x "$VENV/bin/python" ]; then
    python3 -m venv "$VENV"
    "$VENV/bin/pip" install -q --upgrade pip
    "$VENV/bin/pip" install -q torch torchvision --index-url "$TORCH_INDEX"
fi
# opencv < 5: the code is tested on 4.x. pydantic and platformdirs: the
# erase check imports the app's erase step (image_translator), which needs them.
"$VENV/bin/pip" install -q "opencv-python-headless>=4.9,<5" "fonttools>=4.40" \
    "onnx>=1.16,<1.18" pillow "pydantic>=2.0" "platformdirs>=4.0"
PY="$VENV/bin/python"
"$PY" -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU visible'; \
print('GPU:', torch.cuda.get_device_name(0), '| torch', torch.__version__)"
test -f "$DATA/manga109/train/labels.jsonl" || { echo "No exported data in $DATA" >&2; exit 1; }

"$PY" -m training.detection fonts
if [ -n "$HINTS" ] && [ "$SYNTHETIC" != "0" ] && [ -f "$DATA/synthetic/train/labels.jsonl" ]; then
    echo "HINTS is set but $DATA/synthetic already exists (old synthetic pages)." >&2
    echo "Delete $DATA/synthetic first so the pages are rebuilt with the hints." >&2
    exit 1
fi
if [ "$SYNTHETIC" != "0" ] && [ ! -f "$DATA/synthetic/train/labels.jsonl" ]; then
    extra=()
    if [ -n "$HINTS" ]; then
        test -f "$HINTS" || { echo "No hints file at $HINTS" >&2; exit 1; }
        # shellcheck disable=SC2206  # split the options on purpose
        extra=(--hints "$HINTS" $SYNTHETIC_ARGS)
    fi
    "$PY" -m training.detection synthetic --out "$DATA" --count "$SYNTHETIC" \
        --workers "$WORKERS" "${extra[@]}"
fi
if [ -n "$VAL_HINTS" ] && [ ! -f "$VAL_HINTS" ]; then
    echo "No validation hints file at $VAL_HINTS" >&2; exit 1
fi
# Hard validation pages: the det-v4 mix drawn on the validation books. Together
# with the real val pages they pick the best round.
if [ -f "$DATA/manga109/val/labels.jsonl" ] && [ ! -f "$DATA/synthetic/val/labels.jsonl" ]; then
    val_extra=()
    if [ -n "$VAL_HINTS" ]; then val_extra=(--hints "$VAL_HINTS"); fi
    "$PY" -m training.detection synthetic --out "$DATA" --split val --count 600 --seed 7001 \
        --recipe det-v4 --skip-unlabelled-ends --workers "$WORKERS" "${val_extra[@]}"
fi
train="$PY -m training.detection train --data $DATA --val-workers $(( WORKERS < 12 ? WORKERS : 12 ))"
if [ -n "$VAL_HINTS" ]; then train="$train --val-hints $VAL_HINTS"; fi
if [ "$PRESET" = "det-v4" ]; then
    # Without --skip-unlabelled-ends the pages the recipe leaves out come back.
    train="$train --run $DATA/runs/det-v4 --batch-size 32 --workers 16 --crop 896 --epochs 10 \
--lr 3e-4 --warmup-steps 200 --init-from $DATA/runs/det-v3/best.pt --hints $HINTS --hard-repeat 3 \
--skip-unlabelled-ends --mask-pos-weight 2 --tversky-beta 0.7"
else
    train="$train --run runs/<name>"
fi
echo "Ready. Train with: $train"
