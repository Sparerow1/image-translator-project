"""Unit tests for furigana column heuristics."""

from __future__ import annotations

from image_translator.models.geometry import BBox
from image_translator.pipeline.furigana import (
    FuriganaConfig,
    is_furigana_column,
    partition_furigana,
)

CONFIG = FuriganaConfig()


def test_narrow_adjacent_column_is_furigana():
    main = BBox(100, 0, 40, 200)
    furigana = BBox(142, 0, 12, 200)  # narrow, just to the right
    assert is_furigana_column(main, furigana, CONFIG)


def test_wide_column_is_not_furigana():
    main = BBox(100, 0, 40, 200)
    other = BBox(142, 0, 38, 200)  # nearly as wide as main
    assert not is_furigana_column(main, other, CONFIG)


def test_far_column_is_not_furigana():
    main = BBox(100, 0, 40, 200)
    far = BBox(300, 0, 12, 200)  # far away horizontally
    assert not is_furigana_column(main, far, CONFIG)


def test_disabled_config_never_strips():
    main = BBox(100, 0, 40, 200)
    furigana = BBox(142, 0, 12, 200)
    assert not is_furigana_column(main, furigana, FuriganaConfig(enabled=False))


def test_partition_splits_furigana_from_kept():
    main = BBox(100, 0, 40, 200)
    furigana = BBox(142, 0, 12, 200)
    other = BBox(300, 0, 38, 200)
    f, kept = partition_furigana(main, [furigana, other], CONFIG)
    assert f == [furigana]
    assert kept == [other]
