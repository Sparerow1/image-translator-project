"""Training pages for the text detector: real Manga109 pages + synthetic (D10).

Each sample is a random crop of a randomly rescaled page with light
photometric noise, so the model sees text at many sizes and conditions:

- the page is scaled so its long side is about ``long_side`` (the size used
  at inference) times a random factor in ``scale_range``;
- a ``crop`` x ``crop`` window is cut, usually around a random text box so
  most crops contain text; white padding fills small pages;
- boxes are moved with the crop and clipped; a box is kept if at least
  ``min_visible`` of it is inside;
- brightness/contrast/gamma jitter, sometimes a blur.

Pages are never flipped: mirrored Japanese is not realistic text.

Optional *hints* (:mod:`training.detection.train.hints`) add "don't know" regions per page: they
are painted ``IGNORE`` into the mask and moved with the crop like boxes, so
the box head gets no score loss there either. :func:`with_hard_pages`
repeats the pages hints mark as hard.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..dataset.automask import BACKGROUND
from ..dataset.ends import without_unlabelled_ends
from ..dataset.export import PageRecord, read_labels
from ..model.losses import BatchTargets, ImageTargets, LossConfig, image_targets
from ..model.network import SIZE_MULTIPLE
from .hints import PageHint, base_page_id, paint_ignore


@dataclass(frozen=True)
class AugmentConfig:
    """Crop and noise settings."""

    crop: int = 768
    long_side: int = 1024
    scale_range: tuple[float, float] = (0.7, 1.3)
    around_text: float = 0.8
    min_visible: float = 0.4
    blur_probability: float = 0.2


def training_records(data_dir: Path, split: str = "train", *, synthetic: bool = True,
                     skip_unlabelled_ends: bool = False) -> list[tuple[Path, PageRecord]]:
    """``(base folder, record)`` for the exported split, plus synthetic pages if present.

    ``skip_unlabelled_ends`` leaves out real cover, contents and publisher
    pages without labels (:mod:`training.detection.dataset.ends`).
    """
    items = []
    folders = [data_dir / "manga109" / split]
    if synthetic:
        folders.append(data_dir / "synthetic" / split)
    for folder in folders:
        labels = folder / "labels.jsonl"
        if labels.is_file():
            records = read_labels(labels)
            if skip_unlabelled_ends and folder == folders[0]:
                records = without_unlabelled_ends(records)
            items += [(folder, record) for record in records]
    return items


class PageDataset(Dataset):
    """Random training crops.

    Args:
        items: ``(base folder, record)`` pairs (see :func:`training_records`).
        config: Crop/noise settings.
        seed: Base seed; each sample's randomness also depends on the
            sample's draw from torch's random generator, so epochs differ.

        loss_config: Target settings for :func:`~training.detection.model.losses.image_targets`.
        hints: Page hints by page id; a page uses the ignore regions of
            :func:`~training.detection.train.hints.base_page_id` (synthetic pages: their base page).

    Each item is ``(image (1, crop, crop) float32 0..1, mask (crop, crop)
    uint8, boxes (K, 4) float32 x0,y0,x1,y1, box targets)``; the targets
    (:func:`~training.detection.model.losses.image_targets`) are made here so the DataLoader
    workers do that work instead of the training loop.
    """

    def __init__(self, items: list[tuple[Path, PageRecord]],
                 config: AugmentConfig | None = None, seed: int = 0,
                 loss_config: LossConfig | None = None,
                 hints: dict[str, PageHint] | None = None) -> None:
        self.items = items
        self.config = config or AugmentConfig()
        self.seed = seed
        self.loss_config = loss_config
        self.hints = hints or {}
        if self.config.crop % SIZE_MULTIPLE:
            raise ValueError(f"crop must be a multiple of {SIZE_MULTIPLE}, got "
                             f"{self.config.crop}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                                               ImageTargets]:
        # Drawn from torch's generator, which DataLoader seeds per worker and
        # epoch and which advances per sample, so every epoch sees new crops.
        rng = random.Random(int(torch.randint(2**62, ())) ^ hash((self.seed, index)))
        base, record = self.items[index]
        gray = cv2.imread(str(base / record.image), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(base / record.mask), cv2.IMREAD_GRAYSCALE)
        if gray is None or mask is None:
            raise FileNotFoundError(f"Missing image or mask for {record.id} in {base}")
        boxes = np.asarray(record.boxes, dtype=np.float32).reshape(-1, 4)
        hint = self.hints.get(base_page_id(record))
        regions = np.asarray(hint.ignore if hint else [], dtype=np.float32).reshape(-1, 4)
        if len(regions):
            mask = paint_ignore(mask, regions.astype(int).tolist())
        image, mask, boxes, regions = augment_page(gray, mask, boxes, regions, self.config, rng)
        box_tensor = torch.from_numpy(boxes)
        crop = self.config.crop
        return (torch.from_numpy(image)[None], torch.from_numpy(mask), box_tensor,
                image_targets(box_tensor, crop, crop, self.loss_config,
                              torch.from_numpy(regions)))


def with_hard_pages(items: list[tuple[Path, PageRecord]], hints: dict[str, PageHint],
                    repeat: int) -> list[tuple[Path, PageRecord]]:
    """``items`` with every real page that ``hints`` marks hard listed ``repeat`` times.

    Synthetic pages are not repeated (their base page's hint describes the
    real text only). ``repeat`` <= 1 returns ``items`` unchanged.
    """
    if repeat <= 1:
        return items
    out = []
    for item in items:
        record = item[1]
        hint = hints.get(record.id) if record.source != "synthetic" else None
        out.extend([item] * (repeat if hint is not None and hint.hard else 1))
    return out


def augment(gray: np.ndarray, mask: np.ndarray, boxes: np.ndarray, config: AugmentConfig,
            rng: random.Random) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rescale, crop and add noise to one page (see the module docstring)."""
    empty = np.zeros((0, 4), np.float32)
    image, mask, boxes, _ = augment_page(gray, mask, boxes, empty, config, rng)
    return image, mask, boxes


def augment_page(gray: np.ndarray, mask: np.ndarray, boxes: np.ndarray, regions: np.ndarray,
                 config: AugmentConfig, rng: random.Random
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """:func:`augment` that also moves ``(J, 4)`` ignore ``regions`` with the crop.

    A region is kept, clipped to the crop, if any of it is inside. The crop
    is chosen from the labelled ``boxes`` only, so the random draws (and
    the crop) are the same as without regions.
    """
    height, width = gray.shape
    scale = config.long_side / max(height, width) * rng.uniform(*config.scale_range)
    new_w, new_h = max(1, round(width * scale)), max(1, round(height * scale))
    gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA
                      if scale < 1 else cv2.INTER_LINEAR)
    mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    boxes = boxes * scale
    crop = config.crop
    x0, y0 = _crop_origin(new_w, new_h, boxes, crop, config.around_text, rng)
    canvas = np.full((crop, crop), 255, np.uint8)
    canvas_mask = np.full((crop, crop), BACKGROUND, np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(new_w, x0 + crop), min(new_h, y0 + crop)
    canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = gray[sy0:sy1, sx0:sx1]
    canvas_mask[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = mask[sy0:sy1, sx0:sx1]
    boxes = _crop_boxes(boxes, x0, y0, crop, config.min_visible)
    regions = _crop_regions(np.asarray(regions, np.float32).reshape(-1, 4) * scale, x0, y0, crop)
    image = _photometric(canvas, config, rng)
    return image, canvas_mask, boxes, regions


def _crop_origin(width: int, height: int, boxes: np.ndarray, crop: int, around_text: float,
                 rng: random.Random) -> tuple[int, int]:
    """Top-left corner of the crop (may be negative when the page is smaller)."""
    def pick(size: int, lo: float, hi: float) -> int:
        if size <= crop:
            return -rng.randint(0, crop - size)
        low = int(max(0, min(size - crop, hi - crop)))
        high = int(min(size - crop, max(0, lo)))
        return rng.randint(min(low, high), max(low, high))

    if len(boxes) and rng.random() < around_text:
        box = boxes[rng.randrange(len(boxes))]
        return pick(width, box[0], box[2]), pick(height, box[1], box[3])
    return pick(width, 0, width), pick(height, 0, height)


def _crop_boxes(boxes: np.ndarray, x0: int, y0: int, crop: int,
                min_visible: float) -> np.ndarray:
    """Move boxes into crop coordinates; keep those mostly inside."""
    if len(boxes) == 0:
        return np.zeros((0, 4), np.float32)
    moved = boxes - np.array([x0, y0, x0, y0], dtype=np.float32)
    clipped = moved.clip(0, crop)
    area = (moved[:, 2] - moved[:, 0]) * (moved[:, 3] - moved[:, 1])
    visible = (clipped[:, 2] - clipped[:, 0]) * (clipped[:, 3] - clipped[:, 1])
    keep = (visible >= min_visible * np.maximum(area, 1e-6)) & (visible >= 4)
    return clipped[keep].astype(np.float32)


def _crop_regions(regions: np.ndarray, x0: int, y0: int, crop: int) -> np.ndarray:
    """Move regions into crop coordinates; keep any that overlap the crop."""
    if len(regions) == 0:
        return np.zeros((0, 4), np.float32)
    clipped = (regions - np.array([x0, y0, x0, y0], dtype=np.float32)).clip(0, crop)
    keep = (clipped[:, 2] > clipped[:, 0]) & (clipped[:, 3] > clipped[:, 1])
    return clipped[keep].astype(np.float32)


def _photometric(gray: np.ndarray, config: AugmentConfig, rng: random.Random) -> np.ndarray:
    image = gray.astype(np.float32) / 255.0
    contrast = rng.uniform(0.8, 1.2)
    brightness = rng.uniform(-0.08, 0.08)
    image = (image - 0.5) * contrast + 0.5 + brightness
    image = np.clip(image, 0, 1) ** rng.uniform(0.8, 1.25)
    if rng.random() < config.blur_probability:
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.4, 1.1))
    return np.clip(image, 0, 1).astype(np.float32)


def worker_init(_worker_id: int) -> None:
    """DataLoader worker setup: one OpenCV thread per worker (workers already run in parallel)."""
    cv2.setNumThreads(1)


def collate(batch: list[tuple]
            ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], BatchTargets]:
    """Stack images, masks and box targets; keep boxes as a list (counts differ)."""
    images, masks, boxes, targets = zip(*batch, strict=True)
    return (torch.stack(images), torch.stack(masks), list(boxes),
            BatchTargets.stack(list(targets)))
