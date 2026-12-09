"""Axis-aligned geometry primitives used by detection, crop, and typeset.

Pure, dependency-free value objects so region math is trivially unit-testable
(see ``.claude/skills/python-testing``).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BBox:
    """An axis-aligned bounding box in image pixel coordinates.

    Coordinates use the image convention: ``x`` grows right, ``y`` grows down.
    ``x`` / ``y`` are the top-left corner; ``width`` / ``height`` are positive.
    """

    x: float
    y: float
    width: float
    height: float

    def __post_init__(self) -> None:
        if self.width < 0 or self.height < 0:
            raise ValueError(f"BBox dimensions must be non-negative: {self!r}")

    @property
    def x2(self) -> float:
        """Right edge (exclusive-ish) x coordinate."""
        return self.x + self.width

    @property
    def y2(self) -> float:
        """Bottom edge y coordinate."""
        return self.y + self.height

    @property
    def area(self) -> float:
        """Box area in square pixels."""
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        """Center point ``(cx, cy)``."""
        return (self.x + self.width / 2, self.y + self.height / 2)

    def padded(self, px: float, *, max_width: float | None = None,
               max_height: float | None = None) -> BBox:
        """Return a copy expanded by ``px`` on every side, clamped to bounds.

        Args:
            px: Pixels to add on each side (the box grows by ``2*px`` total).
            max_width: Optional image width to clamp the right edge to.
            max_height: Optional image height to clamp the bottom edge to.
        """
        x = max(0.0, self.x - px)
        y = max(0.0, self.y - px)
        x2 = self.x2 + px
        y2 = self.y2 + px
        if max_width is not None:
            x2 = min(max_width, x2)
        if max_height is not None:
            y2 = min(max_height, y2)
        return BBox(x, y, max(0.0, x2 - x), max(0.0, y2 - y))

    def intersection(self, other: BBox) -> BBox | None:
        """Return the overlapping box, or ``None`` if they do not overlap."""
        x = max(self.x, other.x)
        y = max(self.y, other.y)
        x2 = min(self.x2, other.x2)
        y2 = min(self.y2, other.y2)
        if x2 <= x or y2 <= y:
            return None
        return BBox(x, y, x2 - x, y2 - y)

    def iou(self, other: BBox) -> float:
        """Intersection-over-union with ``other`` in ``[0, 1]``."""
        inter = self.intersection(other)
        if inter is None:
            return 0.0
        union = self.area + other.area - inter.area
        return inter.area / union if union > 0 else 0.0

    def contains_center_of(self, other: BBox) -> bool:
        """Whether ``other``'s center lies inside this box."""
        cx, cy = other.center
        return self.x <= cx <= self.x2 and self.y <= cy <= self.y2

    def to_int_tuple(self) -> tuple[int, int, int, int]:
        """Return ``(left, top, right, bottom)`` rounded to ints for cropping."""
        return (int(round(self.x)), int(round(self.y)),
                int(round(self.x2)), int(round(self.y2)))
