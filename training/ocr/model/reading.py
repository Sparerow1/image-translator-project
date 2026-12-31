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


def similar_batches(sizes: np.ndarray, batch: int) -> list[np.ndarray]:
    """Group pictures of similar ``(height, width)`` into batches, to pad little.

    Sorted by height into a few strips, then by width inside each: sorting by one side only
    puts wide and narrow pictures of the same height together.
    """
    order = np.argsort(sizes[:, 0], kind="stable")
    count = math.ceil(len(order) / batch)
    strip = batch * max(1, round(math.sqrt(count)))
    order = np.concatenate([part[np.argsort(sizes[part, 1], kind="stable")]
                            for part in (order[i:i + strip] for i in range(0, len(order), strip))])
    return [order[i:i + batch] for i in range(0, len(order), batch)]


def stack(images: Sequence[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepared pictures as one padded batch, and their ``(height, width)``.

    White is 0 and black -2, so the padding looks like more paper.
    """
    sizes = torch.tensor([image.shape for image in images])
    height, width = (-(-int(side) // STRIDE) * STRIDE for side in sizes.amax(0))
    batch = torch.zeros(len(images), 1, height, width)
    for i, image in enumerate(images):
        batch[i, 0, :image.shape[0], :image.shape[1]] = torch.from_numpy(
            image.astype(np.float32) / 127.5 - 2)
    return batch, sizes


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
            picture, mask = model.encode(pixels.to(device), sizes.to(device))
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
