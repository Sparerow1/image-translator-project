"""Training batches: real and drawn blocks, slightly changed each time."""

from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from ..dataset.packs import PackSet
from ..dataset.reader import CROP_PADDING
from ..model.reading import balanced_batches, prepare, prepared_size, stack
from ..model.vocab import END, PAD, START, Vocab

_POOL = 256  # Batches planned together: the more, the better their blocks match in size.


def _draw(kind: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    """``count`` random entries of ``kind``; none comes again before all have come once."""
    rounds = [rng.permutation(kind) for _ in range(count // len(kind))]
    return np.concatenate([*rounds, rng.choice(kind, count % len(kind), replace=False)])


@dataclass(frozen=True, slots=True)
class AugmentConfig:
    """How blocks are changed."""

    box_jitter: float = 3.0
    """Spread, in page pixels, of the box edges of real blocks."""
    stretch: float = 0.12
    rotate_prob: float = 0.2
    rotate_degrees: float = 3.0
    tone_prob: float = 0.3
    blur_prob: float = 0.1
    noise_prob: float = 0.1


def cut(image: np.ndarray, box: tuple[int, ...] | None, rng: random.Random | None = None,
        jitter: float = 0.0) -> np.ndarray:
    """The block inside its margin, padded as the app does, with moved edges if ``rng`` is given."""
    if box is None:
        return image
    x0, y0, x1, y1 = box
    # Outwards more than inwards: a box that cuts into letters makes the label wrong.
    moves = [max(-1, round(rng.gauss(0, jitter))) if rng else 0 for _ in range(4)]
    left, top, right, bottom = (CROP_PADDING + move for move in moves)
    return image[max(0, y0 - top):y1 + bottom, max(0, x0 - left):x1 + right]


def augment(gray: np.ndarray, rng: random.Random, config: AugmentConfig) -> np.ndarray:
    """A slightly stretched, turned, re-toned, blurred or noisy copy of ``gray``."""
    height, width = gray.shape
    size = [max(8, round(side * rng.uniform(1 - config.stretch, 1 + config.stretch)))
            for side in (width, height)]
    gray = cv2.resize(gray, size, interpolation=cv2.INTER_LINEAR)
    if rng.random() < config.rotate_prob:
        angle = rng.gauss(0, config.rotate_degrees / 2)
        turn = cv2.getRotationMatrix2D((size[0] / 2, size[1] / 2), angle, 1)
        # Room for the corners, so that no letter is turned out of the picture.
        spread = abs(np.sin(np.radians(angle)))
        wider, taller = round(size[0] + size[1] * spread), round(size[1] + size[0] * spread)
        turn[:, 2] += (wider - size[0]) / 2, (taller - size[1]) / 2
        gray = cv2.warpAffine(gray, turn, (wider, taller), borderMode=cv2.BORDER_REPLICATE)
    values = gray.astype(np.float32)
    if rng.random() < config.tone_prob:
        low, high = rng.uniform(0, 60), rng.uniform(190, 255)
        values = low + values * (high - low) / 255
    if rng.random() < config.blur_prob:
        values = cv2.GaussianBlur(values, (0, 0), rng.uniform(0.3, 0.9))
    if rng.random() < config.noise_prob:
        noise = np.random.default_rng(rng.getrandbits(64))
        values = values + noise.normal(0, rng.uniform(2, 10), values.shape)
    return np.clip(values + 0.5, 0, 255).astype(np.uint8)


class BlockDataset(Dataset):
    """Items are asked for as ``(block, seed)``; the seed fixes how the block is changed."""

    def __init__(self, packs: PackSet, vocab: Vocab, config: AugmentConfig) -> None:
        self.packs, self.vocab, self.config = packs, vocab, config

    def __len__(self) -> int:
        return len(self.packs)

    def __getitem__(self, item: tuple[int, int]) -> tuple[np.ndarray, list[int]]:
        index, seed = item
        cv2.setNumThreads(0)
        rng = random.Random(seed)
        image = cut(self.packs.image(index), self.packs.boxes[index], rng, self.config.box_jitter)
        return prepare(augment(image, rng, self.config)), self.vocab.encode(self.packs.texts[index])


def collate(items: list[tuple[np.ndarray, list[int]]]
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(pictures, sizes, tokens written so far, wanted, next tokens)``.

    The first three are padded. ``wanted`` are the places of real letters (and the end) among
    all places of the third, and ``next tokens`` what comes after each of those.
    """
    pictures, sizes = stack([image for image, _ in items])
    length = max(len(tokens) for _, tokens in items) + 1
    before = torch.full((len(items), length), PAD)
    for i, (_, tokens) in enumerate(items):
        before[i, :len(tokens) + 1] = torch.tensor([START, *tokens])
    after = torch.tensor([token for _, tokens in items for token in (*tokens, END)])
    return pictures, sizes, before, (before != PAD).flatten().nonzero()[:, 0], after


class BlockBatches(Sampler[list[tuple[int, int]]]):
    """Endless-style batches for steps ``start`` to ``steps``.

    Each batch depends only on the seed and its step, so a resumed run goes on exactly where
    it stopped.

    Args:
        packs: All blocks. ``real`` and ``drawn`` hold the usable indices of each kind.
        batch: Blocks per batch on average: many small ones or few large ones, so that each
            batch needs about the same GPU memory.
        real_share: Share of real blocks (ignored if one kind is missing).
    """

    def __init__(self, packs: PackSet, real: np.ndarray, drawn: np.ndarray, *, batch: int,
                 real_share: float, seed: int, start: int, steps: int) -> None:
        if not len(real) + len(drawn):
            raise ValueError("No blocks to train on")
        self._real, self._drawn = real, drawn
        self._share = 0.0 if not len(real) else 1.0 if not len(drawn) else real_share
        self._batch, self._seed, self._start, self._steps = batch, seed, start, steps
        self._sizes = np.array([prepared_size(*map(int, size))[::-1] for size in packs.sizes],
                                 np.int32)

    def __len__(self) -> int:
        return max(0, self._steps - self._start)

    def _plan(self, pool: int) -> list[list[tuple[int, int]]]:
        rng = np.random.default_rng([self._seed, pool])
        count = _POOL * self._batch
        real = round(count * self._share)
        picked = np.concatenate([
            _draw(kind, size, rng)
            for kind, size in ((self._real, real), (self._drawn, count - real)) if size])
        groups = balanced_batches(self._sizes[picked], _POOL)
        first = (self._seed << 48) + pool * count
        return [[(int(picked[i]), first + int(i)) for i in groups[n]]
                for n in rng.permutation(len(groups))]

    def __iter__(self) -> Iterator[list[tuple[int, int]]]:
        for step in range(self._start, self._steps):
            if step == self._start or step % _POOL == 0:
                plan = self._plan(step // _POOL)
            yield plan[step % _POOL]
