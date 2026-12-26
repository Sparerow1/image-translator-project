"""Run the PyTorch text detector on a page (D10).

Page preparation and box decoding live in
:mod:`image_translator.providers.text_net`, shared with the app's ONNX detector.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from image_translator.providers.text_net import (
    DEFAULT_LONG_SIDE,
    Detections,
    PreparedPage,
    decode_boxes,
    prepare_page,
    to_page,
)

if TYPE_CHECKING:
    import torch

    from .network import TextDetector

__all__ = ["DEFAULT_LONG_SIDE", "Detections", "PreparedPage", "decode_boxes", "predict",
           "prepare_page", "to_page"]


def predict(model: TextDetector, gray: np.ndarray, *, long_side: int = DEFAULT_LONG_SIDE,
            score_threshold: float = 0.3, device: torch.device | str = "cpu") -> Detections:
    """Run the PyTorch model on one uint8 grey page (no gradients, eval mode)."""
    import torch

    prepared = prepare_page(gray, long_side)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(prepared.image)[None, None].to(device)
        out = model(x)
        scores = [torch.sigmoid(s[0, 0]).float().cpu().numpy() for s in out.scores]
        dists = [d[0].float().cpu().numpy() for d in out.distances]
        ctrs = [torch.sigmoid(c[0, 0]).float().cpu().numpy() for c in out.centerness]
        mask = torch.sigmoid(out.mask[0, 0]).float().cpu().numpy()
    model.train(was_training)
    boxes, conf = decode_boxes(scores, dists, ctrs, score_threshold=score_threshold)
    return to_page(prepared, boxes, conf, mask)
