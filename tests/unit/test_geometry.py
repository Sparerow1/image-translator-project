"""Unit tests for BBox geometry."""

from __future__ import annotations

import pytest

from image_translator.models.geometry import BBox


def test_bbox_basic_properties():
    box = BBox(10, 20, 30, 40)
    assert box.x2 == 40
    assert box.y2 == 60
    assert box.area == 1200
    assert box.center == (25, 40)


def test_bbox_rejects_negative_dimensions():
    with pytest.raises(ValueError):
        BBox(0, 0, -1, 5)


def test_padded_clamps_to_image_bounds():
    box = BBox(2, 2, 10, 10)
    padded = box.padded(5, max_width=15, max_height=15)
    assert padded.x == 0 and padded.y == 0
    assert padded.x2 == 15 and padded.y2 == 15


def test_intersection_and_iou():
    a = BBox(0, 0, 10, 10)
    b = BBox(5, 5, 10, 10)
    inter = a.intersection(b)
    assert inter == BBox(5, 5, 5, 5)
    assert a.iou(b) == pytest.approx(25 / 175)


def test_no_intersection_returns_none():
    a = BBox(0, 0, 5, 5)
    b = BBox(10, 10, 5, 5)
    assert a.intersection(b) is None
    assert a.iou(b) == 0.0


def test_contains_center_of():
    outer = BBox(0, 0, 100, 100)
    inner = BBox(10, 10, 20, 20)  # center (20, 20), well away from outer's center
    assert outer.contains_center_of(inner)
    assert not inner.contains_center_of(outer)


def test_to_int_tuple_rounds():
    assert BBox(1.4, 2.6, 3.5, 4.4).to_int_tuple() == (1, 3, 5, 7)
