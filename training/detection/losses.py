"""Training targets and losses for :class:`~.model.TextDetector` (D10).

Box targets follow FCOS with one change for manga: a box is assigned to a
pyramid level by its **short** side, not its longest distance. Text columns
are long and thin (e.g. 20 x 300 px); by the longest side they would go to
the stride-32 level, where no grid point may fall inside them.

- A grid point is positive for a box if it lies inside the box, within
  ``center_radius`` strides of the box centre, on the box's level. If it
  lies in several boxes, the smallest one wins.
- A box with no positive point (very small) gets the stride-8 point closest
  to its centre.

Mask loss: binary cross-entropy plus soft Dice, both skipping ``IGNORE``
pixels (boxes whose auto mask failed the quality check, gutter slivers).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torchvision.ops import generalized_box_iou_loss, sigmoid_focal_loss

from .automask import IGNORE, TEXT
from .model import STRIDES, DetectorOutput

LEVEL_LIMITS = (40.0, 96.0)
"""Short-side limits (pixels) between the stride 8 / 16 / 32 levels."""


@dataclass(frozen=True)
class LossConfig:
    """Loss weights and target settings."""

    center_radius: float = 1.5
    box_weight: float = 1.0
    centerness_weight: float = 1.0
    mask_weight: float = 1.0
    dice_weight: float = 1.0


def grid_points(height: int, width: int, stride: int, device: torch.device) -> torch.Tensor:
    """Cell centres ``(H*W, 2)`` (x, y) in input pixels for a level of ``stride``."""
    ys = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) * stride
    xs = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) * stride
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)


def box_level(boxes: torch.Tensor) -> torch.Tensor:
    """Level index (0..2) for each ``(K, 4)`` x0,y0,x1,y1 box, by its short side."""
    short = torch.minimum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    level = torch.zeros(len(boxes), dtype=torch.long, device=boxes.device)
    for limit in LEVEL_LIMITS:
        level += (short > limit).long()
    return level


@dataclass
class LevelTargets:
    """Targets for one image, all levels concatenated (points in level order)."""

    labels: torch.Tensor      # (P,) bool: positive point
    boxes: torch.Tensor       # (P, 4) assigned box (only meaningful where positive)
    points: torch.Tensor      # (P, 2)
    strides: torch.Tensor     # (P,)
    fallback: torch.Tensor | None = None
    """(P,) bool: positive only because its box covers no grid point."""

    def __post_init__(self) -> None:
        if self.fallback is None:
            self.fallback = torch.zeros_like(self.labels)


def assign_targets(boxes: torch.Tensor, sizes: list[tuple[int, int]],
                   config: LossConfig | None = None) -> LevelTargets:
    """Assign one image's boxes to grid points.

    Args:
        boxes: ``(K, 4)`` x0,y0,x1,y1 boxes in input pixels (may be empty).
        sizes: ``(H, W)`` of each level's feature map, in :data:`STRIDES` order.
        config: For ``center_radius``.
    """
    config = config or LossConfig()
    device = boxes.device
    points, strides, levels = [], [], []
    for level, ((h, w), stride) in enumerate(zip(sizes, STRIDES, strict=True)):
        p = grid_points(h, w, stride, device)
        points.append(p)
        strides.append(torch.full((len(p),), float(stride), device=device))
        levels.append(torch.full((len(p),), level, device=device, dtype=torch.long))
    points_all = torch.cat(points)
    strides_all = torch.cat(strides)
    levels_all = torch.cat(levels)
    count = len(points_all)
    labels = torch.zeros(count, dtype=torch.bool, device=device)
    assigned = torch.zeros(count, 4, device=device)
    if len(boxes) == 0:
        return LevelTargets(labels, assigned, points_all, strides_all)
    px, py = points_all[:, 0:1], points_all[:, 1:2]                     # (P, 1)
    x0, y0, x1, y1 = (boxes[:, i][None, :] for i in range(4))           # (1, K)
    inside = (px > x0) & (px < x1) & (py > y0) & (py < y1)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    radius = config.center_radius * strides_all[:, None]
    near = ((px - cx).abs() <= radius) & ((py - cy).abs() <= radius)
    on_level = levels_all[:, None] == box_level(boxes)[None, :]
    candidate = inside & near & on_level                               # (P, K)
    area = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))[None, :]
    area = torch.where(candidate, area.expand_as(candidate), torch.full_like(candidate,
                       float("inf"), dtype=torch.float32))
    best_area, best = area.min(dim=1)
    labels = torch.isfinite(best_area)
    # Boxes with no point (thin columns, tiny text): the free stride-8 point
    # nearest the box centre. It may lie just outside the box, so the loss
    # trains it with a fixed weight instead of its (zero) centerness.
    covered = torch.zeros(len(boxes), dtype=torch.bool, device=device)
    covered[best[labels]] = True
    fallback = torch.zeros_like(labels)
    fine = levels_all == 0
    fine_points = points_all[fine]
    fine_index = torch.nonzero(fine).squeeze(1)
    for k in torch.nonzero(~covered).squeeze(1).tolist():
        centre = torch.stack([cx[0, k], cy[0, k]])
        distance = ((fine_points - centre) ** 2).sum(1)
        distance[labels[fine_index]] = float("inf")  # already taken by another box
        if not torch.isfinite(distance).any():
            continue
        nearest = fine_index[distance.argmin()]
        labels[nearest] = True
        fallback[nearest] = True
        best[nearest] = k
    assigned = boxes[best]
    return LevelTargets(labels, assigned, points_all, strides_all, fallback)


def centerness_target(points: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """FCOS centerness (0..1) of ``points`` inside their ``boxes``."""
    left = (points[:, 0] - boxes[:, 0]).clamp(min=0)
    top = (points[:, 1] - boxes[:, 1]).clamp(min=0)
    right = (boxes[:, 2] - points[:, 0]).clamp(min=0)
    bottom = (boxes[:, 3] - points[:, 1]).clamp(min=0)
    lr = torch.minimum(left, right) / torch.maximum(left, right).clamp(min=1e-6)
    tb = torch.minimum(top, bottom) / torch.maximum(top, bottom).clamp(min=1e-6)
    return torch.sqrt((lr * tb).clamp(min=0))


def decode(points: torch.Tensor, distances: torch.Tensor) -> torch.Tensor:
    """Boxes ``(P, 4)`` from points and left/top/right/bottom distances."""
    return torch.stack([points[:, 0] - distances[:, 0], points[:, 1] - distances[:, 1],
                        points[:, 0] + distances[:, 2], points[:, 1] + distances[:, 3]], dim=1)


def _flatten(levels: list[torch.Tensor], index: int) -> torch.Tensor:
    """``(P, C)`` from per-level ``(N, C, H, W)`` maps for image ``index``."""
    return torch.cat([t[index].flatten(1).transpose(0, 1) for t in levels])


def mask_loss(logits: torch.Tensor, masks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """BCE and soft-Dice losses over non-``IGNORE`` pixels.

    Args:
        logits: ``(N, 1, H, W)`` mask logits.
        masks: ``(N, H, W)`` uint8 masks (``TEXT``/``BACKGROUND``/``IGNORE``).
    """
    valid = (masks != IGNORE).unsqueeze(1).float()
    target = (masks == TEXT).unsqueeze(1).float()
    logits = logits.float()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    bce = (bce * valid).sum() / valid.sum().clamp(min=1)
    prob = torch.sigmoid(logits) * valid
    inter = (prob * target).sum(dim=(1, 2, 3))
    union = prob.sum(dim=(1, 2, 3)) + (target * valid).sum(dim=(1, 2, 3))
    dice = 1 - (2 * inter + 1) / (union + 1)
    return bce, dice.mean()


def detector_loss(out: DetectorOutput, boxes: list[torch.Tensor], masks: torch.Tensor,
                  config: LossConfig | None = None) -> dict[str, torch.Tensor]:
    """All losses for a batch; ``"total"`` is the weighted sum to back-propagate.

    Args:
        out: The network output for the batch.
        boxes: Per image ``(K, 4)`` x0,y0,x1,y1 boxes in input pixels.
        masks: ``(N, H, W)`` uint8 masks.
        config: Loss weights.
    """
    config = config or LossConfig()
    sizes = [tuple(t.shape[-2:]) for t in out.scores]
    score_terms, box_terms, ctr_terms = [], [], []
    positives = 0
    box_weight_sum = 0.0
    for i, image_boxes in enumerate(boxes):
        targets = assign_targets(image_boxes, sizes, config)
        score = _flatten(out.scores, i).squeeze(1).float()
        score_terms.append(sigmoid_focal_loss(score, targets.labels.float(), reduction="sum"))
        pos = targets.labels
        positives += int(pos.sum())
        if pos.any():
            dist = _flatten(out.distances, i)[pos].float()
            ctr = _flatten(out.centerness, i).squeeze(1)[pos].float()
            points = targets.points[pos]
            gt = targets.boxes[pos]
            ctr_target = torch.where(targets.fallback[pos], 1.0,
                                     centerness_target(points, gt))
            giou = generalized_box_iou_loss(decode(points, dist), gt, reduction="none")
            box_terms.append((giou * ctr_target).sum())
            box_weight_sum += float(ctr_target.sum())
            ctr_terms.append(F.binary_cross_entropy_with_logits(ctr, ctr_target,
                                                                reduction="sum"))
    norm = max(1, positives)
    zero = out.mask.sum() * 0
    score_loss = torch.stack(score_terms).sum() / norm
    box_loss = torch.stack(box_terms).sum() / max(box_weight_sum, 1e-6) if box_terms else zero
    ctr_loss = torch.stack(ctr_terms).sum() / norm if ctr_terms else zero
    bce, dice = mask_loss(out.mask, masks)
    total = (score_loss + config.box_weight * box_loss + config.centerness_weight * ctr_loss
             + config.mask_weight * bce + config.dice_weight * dice)
    return {"total": total, "score": score_loss.detach(), "box": box_loss.detach(),
            "centerness": ctr_loss.detach(), "mask_bce": bce.detach(), "mask_dice": dice.detach()}
