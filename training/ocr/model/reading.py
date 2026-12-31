"""Prepare text-block pictures and read them with a trained network."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from .network import STRIDE, OcrNetwork
from .vocab import END, PAD, START, Vocab

ENLARGE = 2.0
"""Page letters are only about 20 px high."""
MAX_AREA = 384 * 384
MAX_SIDE = 768
MIN_SIDE = 32


@dataclass(frozen=True, slots=True)
class Reading:
    """What the network read, and how sure it is (0..1, the average per character)."""

    text: str
    confidence: float


def prepared_size(width: int, height: int) -> tuple[int, int]:
    """Width and height a ``width`` x ``height`` block is resized to, keeping its shape."""
    scale = min(ENLARGE, math.sqrt(MAX_AREA / (width * height)), MAX_SIDE / max(width, height))
    return max(MIN_SIDE, round(width * scale)), max(MIN_SIDE, round(height * scale))


def prepare(gray: np.ndarray) -> np.ndarray:
    """Resize a grayscale block for the network."""
    size = prepared_size(gray.shape[1], gray.shape[0])
    shrink = size[0] * size[1] < gray.size
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC)


def _by_shape(sizes: np.ndarray, count: int) -> np.ndarray:
    """An order for ``count`` batches in which neighbours have a similar height and width.

    Sorted by height into a few strips, then by width inside each: sorting by one side only
    puts wide and narrow pictures of the same height together. Every second strip runs from
    wide to narrow, so that shapes don't jump where two strips meet.
    """
    order = np.argsort(sizes[:, 0], kind="stable")
    strips = np.array_split(order, max(1, round(math.sqrt(count))))
    return np.concatenate([part[np.argsort(sizes[part, 1], kind="stable")][::-1 if n % 2 else 1]
                           for n, part in enumerate(strips)])


BLOCK_COST = 8192
"""What writing a block's text costs on top of looking at it, in pixels (roughly)."""


def balanced_batches(sizes: np.ndarray, count: int) -> list[np.ndarray]:
    """Exactly ``count`` batches of similar pictures, all about as heavy with their padding.

    Small blocks come in large batches and large ones in small batches, so every batch fills
    the GPU's memory about equally.
    """
    if not 0 < count <= len(sizes):
        raise ValueError(f"Cannot make {count} batches of {len(sizes)} pictures")
    order = _by_shape(sizes, count)
    sides = -(-sizes[order].astype(np.int64) // STRIDE) * STRIDE

    def cut(budget: int) -> list[int] | None:
        """Where each batch starts, or ``None`` if ``budget`` needs too many batches."""
        starts, at = [], 0
        while at < len(sides):
            if len(starts) == count:
                return None
            starts.append(at)
            size = 1024
            while True:  # Look further ahead until the budget is used up.
                largest = np.maximum.accumulate(sides[at:at + size])
                cost = (largest.prod(1) + BLOCK_COST) * np.arange(1, len(largest) + 1)
                fits = int(np.searchsorted(cost, budget, "right"))
                if fits < size or at + size >= len(sides):
                    break
                size *= 4
            at += fits
        return starts

    low = int(sides.prod(1).max()) + BLOCK_COST - 1
    high = (int(sides.max(0).prod()) + BLOCK_COST) * len(sides)
    while high - low > high // 200:
        middle = (low + high) // 2
        low, high = (low, middle) if cut(middle) else (middle, high)
    batches = np.split(order, cut(high)[1:])
    while len(batches) < count:
        at = max(range(len(batches)), key=lambda i: len(batches[i]))
        batches[at:at + 1] = np.array_split(batches[at], 2)
    return batches


def similar_batches(sizes: np.ndarray, batch: int) -> list[np.ndarray]:
    """Batches of ``batch`` pictures of similar ``(height, width)``, to pad little."""
    order = _by_shape(sizes, math.ceil(len(sizes) / batch))
    return [order[i:i + batch] for i in range(0, len(order), batch)]


def stack(images: Sequence[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepared pictures as one batch of bytes padded with white, and their ``(height, width)``."""
    sizes = torch.tensor([image.shape for image in images])
    height, width = (-(-int(side) // STRIDE) * STRIDE for side in sizes.amax(0))
    batch = np.full((len(images), 1, height, width), 255, np.uint8)
    for i, image in enumerate(images):
        batch[i, 0, :image.shape[0], :image.shape[1]] = image
    return torch.from_numpy(batch), sizes


def as_input(pictures: torch.Tensor, device: torch.device) -> torch.Tensor:
    """What the network sees of :func:`stack`'s bytes: white is 0 and black -2.

    Bytes travel to the GPU four times faster than the finished numbers would.
    """
    pictures = pictures.to(device, non_blocking=True).float() / 127.5 - 2
    return pictures.to(memory_format=torch.channels_last) if device.type == "cuda" else pictures


@torch.inference_mode()
def read_blocks(model: OcrNetwork, vocab: Vocab, images: Sequence[np.ndarray], *,
                batch: int = 64) -> list[Reading]:
    """Read grayscale blocks, always taking the likeliest next character."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    ready = [prepare(image) for image in images]
    if not ready:
        return []
    readings: list[Reading] = [Reading("", 0.0)] * len(ready)
    for picked in similar_batches(np.array([image.shape for image in ready]), batch):
        pixels, sizes = stack([ready[i] for i in picked])
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            picture, mask = model.encode(as_input(pixels, device), sizes.to(device))
            state = model.start_writing(picture)
            token = torch.full((len(picked),), START, device=device)
            done = torch.zeros(len(picked), dtype=torch.bool, device=device)
            written, sure = [], []
            for place in range(model.config.max_length):
                scores = model.write_next(token, place, state, mask).float()
                scores[:, [PAD, START]] = -torch.inf
                chance, token = scores.log_softmax(-1).max(-1)
                token = token.masked_fill(done, PAD)
                written.append(token)
                sure.append(chance.masked_fill(done, 0.0))
                done |= token == END
                if done.all():
                    break
        tokens, chances = torch.stack(written, 1), torch.stack(sure, 1)
        average = (chances.sum(1) / (tokens != PAD).sum(1)).exp().tolist()
        for i, row, confidence in zip(picked, tokens.tolist(), average, strict=True):
            readings[i] = Reading(vocab.decode(row), confidence)
    model.train(was_training)
    return readings
