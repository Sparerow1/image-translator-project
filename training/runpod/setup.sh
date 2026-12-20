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
#
# Safe to re-run: existing venv and synthetic pages are kept. Manga109 data
# must stay on the pod (academic licence): never copy it anywhere else.
set -euo pipefail

DATA="${DATA:-$HOME/datasets/manga109-detector}"
SYNTHETIC="${SYNTHETIC:-20000}"
HINTS="${HINTS:-}"
SYNTHETIC_ARGS="${SYNTHETIC_ARGS:---style-weight handwriting=3 --style-weight decorated=2 --big-text-prob 0.15}"
WORKERS="${WORKERS:-$(( $(nproc) > 2 ? $(nproc) - 2 : 1 ))}"

TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}"
VENV="${VENV:-$HOME/venv}"

# A fresh PyTorch in its own venv: pod images can ship a PyTorch older than
# the GPU (torch 2.8 on a B300 ran ~15x slower than torch 2.14 + CUDA 13).
if [ ! -x "$VENV/bin/python" ]; then
    python3 -m venv "$VENV"
    "$VENV/bin/pip" install -q --upgrade pip
    "$VENV/bin/pip" install -q torch torchvision --index-url "$TORCH_INDEX"
fi
"$VENV/bin/pip" install -q "opencv-python-headless>=4.9" "fonttools>=4.40" \
    "onnx>=1.16,<1.18" pillow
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
echo "Ready. Train with: $PY -m training.detection train --run runs/<name> --data $DATA"
