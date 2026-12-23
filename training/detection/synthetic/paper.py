"""Nearly blank pages for synthetic text (D10, det-v4).

Contents pages, afterwords and diary pages are text on plain paper. Such
pages are rare in Manga109's labels, and det-v3 misses their text.
"""

from __future__ import annotations

import random

import cv2
import numpy as np


def blank_page(shape: tuple[int, int], rng: random.Random) -> tuple[np.ndarray, int]:
    """A uint8 ``(height, width)`` page of plain paper, and the width of its margin.

    Mostly white, sometimes grey, dark or covered with a dot tone, and
    sometimes with a drawn frame near the edge. Text belongs inside the margin
    (0 without a frame), so it doesn't cross the frame.
    """
    height, width = shape
    kind = rng.choices(("white", "grey", "dots", "dark"), weights=(0.6, 0.15, 0.15, 0.1))[0]
    paper = {"white": rng.randint(240, 255), "grey": rng.randint(150, 225),
             "dots": rng.randint(240, 255), "dark": rng.randint(0, 40)}[kind]
    page = np.full(shape, paper, np.uint8)
    if kind == "dots":
        period, radius = rng.randint(5, 14), rng.uniform(0.8, 1.6)
        ys, xs = np.mgrid[0:height, 0:width]
        dots = (ys % period - period // 2) ** 2 + (xs % period - period // 2) ** 2 <= radius ** 2
        page[dots] = rng.randint(90, 180)
    margin = 0
    if rng.random() < 0.3:
        inset = round(min(shape) * rng.uniform(0.02, 0.05))
        ink = 255 if kind == "dark" else rng.randint(0, 60)
        cv2.rectangle(page, (inset, inset), (width - 1 - inset, height - 1 - inset), ink,
                      thickness=rng.randint(1, 5))
        margin = inset + 5
    return page, margin
