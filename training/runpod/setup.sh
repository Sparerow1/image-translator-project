#!/usr/bin/env bash
# Prepare a RunPod GPU pod for detector training (D10).
#
# Run on the pod, from the repo root, after the exported data has been
# copied to $DATA (see training/README.md, "Training on RunPod"):
#
#   bash training/runpod/setup.sh            # packages, fonts, 20k synthetic pages
#   SYNTHETIC=0 bash training/runpod/setup.sh  # packages and fonts only
#
# The pod image already has PyTorch with CUDA. Manga109 data must stay on the
# pod (academic licence): never copy it anywhere else.
set -euo pipefail

DATA="${DATA:-$HOME/datasets/manga109-detector}"
SYNTHETIC="${SYNTHETIC:-20000}"
WORKERS="${WORKERS:-$(( $(nproc) > 2 ? $(nproc) - 2 : 1 ))}"

# The pod image's Python is "externally managed" (PEP 668); inside a throwaway
# container installing next to its PyTorch is fine.
python3 -m pip install -q --break-system-packages \
    "opencv-python-headless>=4.9" "fonttools>=4.40" "onnx>=1.16,<1.18"
python3 -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU visible'; \
print('GPU:', torch.cuda.get_device_name(0))"
test -f "$DATA/manga109/train/labels.jsonl" || { echo "No exported data in $DATA" >&2; exit 1; }

python3 -m training.detection fonts
if [ "$SYNTHETIC" != "0" ] && [ ! -f "$DATA/synthetic/train/labels.jsonl" ]; then
    python3 -m training.detection synthetic --out "$DATA" --count "$SYNTHETIC" \
        --workers "$WORKERS"
fi
echo "Ready. Train with: python3 -m training.detection train --run runs/<name> --data $DATA"
