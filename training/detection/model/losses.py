"""Training targets and losses for :class:`~training.detection.model.network.TextDetector` (D10).

Box targets follow FCOS with one change for manga: a box is assigned to a
pyramid level by its **short** side, not its longest distance. Text columns
are long and thin (e.g. 20 x 300 px); by the longest side they would go to
the stride-32 level, where no grid point may fall inside them.

- A grid point is positive for a box if it lies inside the box, within
  ``center_radius`` strides of the box centre, on the box's level. If it
  lies in several boxes, the smallest one wins.
- A box with no positive point (very small) gets the stride-8 point closest
  to its centre.

- Grid points inside an *ignore region* (text found on the page that has
  no label, see :mod:`training.detection.train.hints`) that are not positive for any box get no
  score loss: the model is neither rewarded nor punished there.

Mask loss: binary cross-entropy plus a soft Dice/Tversky loss, both skipping
``IGNORE`` pixels (boxes whose auto mask failed the quality check, gutter
slivers, ignore regions). ``mask_pos_weight`` > 1 makes a missed text pixel
cost more than a wrongly marked one in the BCE; ``tversky_beta`` > 0.5 does
the same in the overlap loss (0.5 is plain Dice).

Speed: target assignment is per image and runs best on the CPU in the
DataLoader workers (:func:`image_targets`, :class:`BatchTargets`); the loss
itself is computed for the whole batch at once on the GPU.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torchvision.ops import generalized_box_iou_loss, sigmoid_focal_loss

from ..dataset.automask import IGNORE, TEXT
from .network import STRIDES, DetectorOutput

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
    mask_pos_weight: float = 1.0
    """BCE weight of ``TEXT`` pixels (1 = same as background)."""
    tversky_beta: float = 0.5
    """Weight of missed text in the overlap loss; false alarms get ``1 - beta``.
    0.5 is the Dice loss."""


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


def level_sizes(height: int, width: int) -> list[tuple[int, int]]:
    """Feature-map ``(H, W)`` per stride for an input of ``height`` x ``width``.

    Both must be multiples of :data:`~training.detection.model.network.SIZE_MULTIPLE`.
    """
    return [(height // stride, width // stride) for stride in STRIDES]


def all_points(sizes: list[tuple[int, int]], device: torch.device) -> torch.Tensor:
    """Grid points ``(P, 2)`` of all levels, in level order."""
    return torch.cat([grid_points(h, w, stride, device)
                      for (h, w), stride in zip(sizes, STRIDES, strict=True)])


ImageTargets = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
"""``(labels, boxes, fallback, ignore)`` of one image (see :func:`image_targets`)."""


@dataclass
class BatchTargets:
    """Box targets of a batch: ``labels``, ``fallback`` and ``ignore`` ``(N, P)``
    bool, ``boxes`` ``(N, P, 4)`` (see :class:`LevelTargets`, :func:`ignore_points`)."""

    labels: torch.Tensor
    boxes: torch.Tensor
    fallback: torch.Tensor
    ignore: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.ignore is None:
            self.ignore = torch.zeros_like(self.labels)

    @classmethod
    def stack(cls, items: list[ImageTargets]) -> BatchTargets:
        """From per-image :func:`image_targets` results."""
        labels, boxes, fallback, ignore = zip(*items, strict=True)
        return cls(torch.stack(labels), torch.stack(boxes), torch.stack(fallback),
                   torch.stack(ignore))

    def pin_memory(self) -> BatchTargets:
        """Copy to page-locked memory. The DataLoader calls this; without it the
        targets stay pageable and every copy to the GPU makes the CPU wait."""
        return BatchTargets(*(t.pin_memory()
                              for t in (self.labels, self.boxes, self.fallback, self.ignore)))

    def to(self, device: torch.device | str) -> BatchTargets:
        """Copy to ``device``."""
        return BatchTargets(*(t.to(device, non_blocking=True)
                              for t in (self.labels, self.boxes, self.fallback, self.ignore)))


def image_targets(boxes: torch.Tensor, height: int, width: int,
                  config: LossConfig | None = None,
                  ignore_boxes: torch.Tensor | None = None) -> ImageTargets:
    """``(labels, boxes, fallback, ignore)`` of one ``height`` x ``width`` input.

    ``ignore_boxes`` ``(J, 4)`` are regions whose grid points get no score
    loss unless they are positive (see :func:`ignore_points`).
    """
    targets = assign_targets(boxes, level_sizes(height, width), config)
    ignore = ignore_points(targets.points, ignore_boxes) & ~targets.labels
    return targets.labels, targets.boxes, targets.fallback, ignore


def ignore_points(points: torch.Tensor, regions: torch.Tensor | None) -> torch.Tensor:
    """``(P,)`` bool: which ``points`` lie inside any of the ``(J, 4)`` x0,y0,x1,y1 ``regions``."""
    if regions is None or len(regions) == 0:
        return torch.zeros(len(points), dtype=torch.bool, device=points.device)
    regions = regions.to(points.device, torch.float32)
    px, py = points[:, 0:1], points[:, 1:2]
    inside = ((px >= regions[None, :, 0]) & (px <= regions[None, :, 2])
              & (py >= regions[None, :, 1]) & (py <= regions[None, :, 3]))
    return inside.any(dim=1)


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


def mask_loss(logits: torch.Tensor, masks: torch.Tensor, config: LossConfig | None = None
              ) -> tuple[torch.Tensor, torch.Tensor]:
    """BCE and soft Dice/Tversky losses over non-``IGNORE`` pixels.

    Args:
        logits: ``(N, 1, H, W)`` mask logits.
        masks: ``(N, H, W)`` uint8 masks (``TEXT``/``BACKGROUND``/``IGNORE``).
        config: For ``mask_pos_weight`` and ``tversky_beta`` (defaults: plain
            BCE and Dice).

    The overlap loss is ``1 - (2TP + 1) / (2TP + 2a*FP + 2b*FN + 1)`` per
    image with soft counts, ``b = tversky_beta`` and ``a = 1 - b``; with
    ``b = 0.5`` it is exactly the Dice loss.
    """
    config = config or LossConfig()
    valid = (masks != IGNORE).unsqueeze(1).float()
    target = (masks == TEXT).unsqueeze(1).float()
    logits = logits.float()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    if config.mask_pos_weight != 1.0:
        bce = bce * (1 + (config.mask_pos_weight - 1) * target)
    bce = (bce * valid).sum() / valid.sum().clamp(min=1)
    prob = torch.sigmoid(logits) * valid
    inter = (prob * target).sum(dim=(1, 2, 3))
    false_pos = prob.sum(dim=(1, 2, 3)) - inter
    false_neg = (target * valid).sum(dim=(1, 2, 3)) - inter
    beta = config.tversky_beta
    overlap = 1 - (2 * inter + 1) / (2 * inter + 2 * (1 - beta) * false_pos
                                     + 2 * beta * false_neg + 1)
    return bce, overlap.mean()


def detector_loss(out: DetectorOutput, boxes: list[torch.Tensor], masks: torch.Tensor,
                  config: LossConfig | None = None,
                  targets: BatchTargets | None = None) -> dict[str, torch.Tensor]:
    """All losses for a batch; ``"total"`` is the weighted sum to back-propagate.

    Args:
        out: The network output for the batch.
        boxes: Per image ``(K, 4)`` x0,y0,x1,y1 boxes in input pixels (used
            only when ``targets`` is not given).
        masks: ``(N, H, W)`` uint8 masks.
        config: Loss weights.
        targets: Box targets made in advance (e.g. by the DataLoader
            workers); computed here from ``boxes`` when ``None``. Best left
            on the CPU: they are copied here.

    Normalisation: the score and centerness losses are divided by the number
    of positive points in the batch, the box loss by the sum of its weights
    (centerness targets; 1 for fallback points).
    """
    config = config or LossConfig()
    sizes = [tuple(t.shape[-2:]) for t in out.scores]
    device = out.mask.device
    if targets is None:
        targets = BatchTargets.stack([
            (t.labels, t.boxes, t.fallback, torch.zeros_like(t.labels))
            for t in (assign_targets(b.to(device), sizes, config) for b in boxes)])
    # Found before the copy to the GPU: there, nonzero makes the CPU wait for the result.
    image_index, point_index = (index.to(device, non_blocking=True) for index
                                in torch.nonzero(targets.labels, as_tuple=True))
    targets = targets.to(device)
    points = all_points(sizes, device)                                       # (P, 2)

    def flat(levels: list[torch.Tensor]) -> torch.Tensor:                    # (N, P, C)
        return torch.cat([t.flatten(2).transpose(1, 2) for t in levels], dim=1).float()

    labels = targets.labels
    norm = labels.sum().clamp(min=1).float()
    score = flat(out.scores).squeeze(2)
    score_loss = sigmoid_focal_loss(score, labels.float(), reduction="none")
    score_loss = (score_loss * (~targets.ignore).float()).sum() / norm
    dist = flat(out.distances)[image_index, point_index]
    ctr = flat(out.centerness).squeeze(2)[image_index, point_index]
    pos_points = points[point_index]
    gt = targets.boxes[image_index, point_index]
    ctr_target = torch.where(targets.fallback[image_index, point_index], 1.0,
                             centerness_target(pos_points, gt))
    giou = generalized_box_iou_loss(decode(pos_points, dist), gt, reduction="none")
    box_loss = (giou * ctr_target).sum() / ctr_target.sum().clamp(min=1e-6)
    ctr_loss = F.binary_cross_entropy_with_logits(ctr, ctr_target, reduction="sum") / norm
    bce, dice = mask_loss(out.mask, masks, config)
    total = (score_loss + config.box_weight * box_loss + config.centerness_weight * ctr_loss
             + config.mask_weight * bce + config.dice_weight * dice)
    return {"total": total, "score": score_loss.detach(), "box": box_loss.detach(),
            "centerness": ctr_loss.detach(), "mask_bce": bce.detach(), "mask_dice": dice.detach()}
