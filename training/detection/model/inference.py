"""Run the text detector on a page: resize/pad, decode boxes, NMS (D10).

The page preparation and box decoding use only NumPy and OpenCV, so the
same code can drive the PyTorch model (training, evaluation) and the ONNX
model in ``cv2.dnn`` (the app, later).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .network import SIZE_MULTIPLE, STRIDES

if TYPE_CHECKING:
    import torch

    from .network import TextDetector

DEFAULT_LONG_SIDE = 1024


@dataclass(frozen=True)
class PreparedPage:
    """A page resized and padded for the network.

    Attributes:
        image: ``(H, W)`` float32 in 0..1, ``H`` and ``W`` multiples of
            :data:`~training.detection.model.network.SIZE_MULTIPLE`; padding is white.
        scale: Network pixels per page pixel.
        size: The page's original ``(height, width)``.
    """

    image: np.ndarray
    scale: float
    size: tuple[int, int]


@dataclass(frozen=True)
class Detections:
    """Detector result in page pixels.

    Attributes:
        boxes: ``(M, 4)`` float32 x0,y0,x1,y1.
        scores: ``(M,)`` float32 confidences (0..1), highest first.
        mask: ``(H, W)`` float32 text-pixel probabilities (0..1).
    """

    boxes: np.ndarray
    scores: np.ndarray
    mask: np.ndarray


def prepare_page(gray: np.ndarray, long_side: int = DEFAULT_LONG_SIDE) -> PreparedPage:
    """Resize ``gray`` (uint8) so its long side is ``long_side``, pad to a multiple of 32."""
    height, width = gray.shape
    scale = long_side / max(height, width)
    new_h, new_w = max(1, round(height * scale)), max(1, round(width * scale))
    resized = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA
                         if scale < 1 else cv2.INTER_LINEAR)
    pad_h = -new_h % SIZE_MULTIPLE
    pad_w = -new_w % SIZE_MULTIPLE
    padded = cv2.copyMakeBorder(resized, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=255)
    return PreparedPage(padded.astype(np.float32) / 255.0, scale, (height, width))


def decode_boxes(scores: list[np.ndarray], distances: list[np.ndarray],
                 centerness: list[np.ndarray], *, score_threshold: float = 0.3,
                 nms_iou: float = 0.5, max_boxes: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """Boxes and confidences in network pixels from per-level probability maps.

    Args:
        scores: per stride ``(H, W)`` text probabilities.
        distances: per stride ``(4, H, W)`` left/top/right/bottom distances.
        centerness: per stride ``(H, W)`` centerness probabilities.
        score_threshold: Minimum text probability of a grid point.
        nms_iou: Overlap above which the weaker of two boxes is dropped.
        max_boxes: Cap on the boxes returned.

    Returns:
        ``(M, 4)`` x0,y0,x1,y1 boxes and ``(M,)`` confidences
        (``sqrt(score * centerness)``), highest first.
    """
    all_boxes, all_conf = [], []
    for score, dist, ctr, stride in zip(scores, distances, centerness, STRIDES, strict=True):
        ys, xs = np.nonzero(score > score_threshold)
        if len(ys) == 0:
            continue
        px = (xs + 0.5) * stride
        py = (ys + 0.5) * stride
        d = dist[:, ys, xs]
        all_boxes.append(np.stack([px - d[0], py - d[1], px + d[2], py + d[3]], axis=1))
        all_conf.append(np.sqrt(score[ys, xs] * ctr[ys, xs]))
    if not all_boxes:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    boxes = np.concatenate(all_boxes).astype(np.float32)
    conf = np.concatenate(all_conf).astype(np.float32)
    rects = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes]
    keep = cv2.dnn.NMSBoxes(rects, conf.tolist(), 0.0, nms_iou, top_k=max_boxes)
    keep = np.asarray(keep, dtype=np.int64).reshape(-1)
    order = keep[np.argsort(-conf[keep])]
    return boxes[order], conf[order]


def to_page(prepared: PreparedPage, boxes: np.ndarray, scores: np.ndarray,
            mask: np.ndarray) -> Detections:
    """Map network-pixel boxes and a padded mask back to page pixels."""
    height, width = prepared.size
    out_boxes = boxes / prepared.scale
    if len(out_boxes):
        out_boxes[:, [0, 2]] = out_boxes[:, [0, 2]].clip(0, width)
        out_boxes[:, [1, 3]] = out_boxes[:, [1, 3]].clip(0, height)
        keep = (out_boxes[:, 2] > out_boxes[:, 0]) & (out_boxes[:, 3] > out_boxes[:, 1])
        out_boxes, scores = out_boxes[keep], scores[keep]
    new_h, new_w = round(height * prepared.scale), round(width * prepared.scale)
    page_mask = cv2.resize(mask[:new_h, :new_w], (width, height),
                           interpolation=cv2.INTER_LINEAR)
    return Detections(out_boxes.astype(np.float32), scores.astype(np.float32),
                      page_mask.astype(np.float32))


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
