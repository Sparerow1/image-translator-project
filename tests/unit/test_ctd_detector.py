"""Unit tests for CTD's own post-processing and the CTDDetector wrapper.

The network itself is replaced by a fake that returns a hand-built ``blk``
tensor, so these tests run offline and check our decoding: thresholds, NMS,
nested-box suppression, scaling back to page pixels, reading order and
orientation. Real-weight runs are in ``tests/integration/test_ctd_real.py``.
"""

from __future__ import annotations

import hashlib
import io

import numpy as np
import pytest
from PIL import Image

from image_translator.errors import ModelLoadError
from image_translator.models.enums import Orientation, RegionKind
from image_translator.models.geometry import BBox
from image_translator.providers.detection import (
    CTDDetector,
    decode_ctd_blocks,
    letterbox,
    orientation_from_box,
    seg_to_page_mask,
    sort_reading_order,
)
from image_translator.providers.weights import WeightSpec


def _row(cx, cy, w, h, obj, cls0=0.0, cls1=1.0):
    return [cx, cy, w, h, obj, cls0, cls1]


def _blk(*rows) -> np.ndarray:
    return np.asarray(rows, dtype=np.float32).reshape(1, -1, 7)


def _decode(blk, *, scale=1.0, size=(1024, 1024), conf=0.2, nms=0.35):
    return decode_ctd_blocks(blk, scale=scale, image_size=size,
                             confidence_threshold=conf, nms_threshold=nms)


# --- letterbox ---------------------------------------------------------------
def test_letterbox_scales_long_side_and_pads_bottom_right():
    rgb = np.full((800, 400, 3), 255, dtype=np.uint8)  # tall page
    canvas, scale = letterbox(rgb, 1024)
    assert canvas.shape == (1024, 1024, 3)
    assert scale == pytest.approx(1024 / 800)
    assert canvas[:1024, :512].min() == 255   # resized page at top-left
    assert canvas[:, 513:].max() == 0         # padding on the right


# --- decode_ctd_blocks -------------------------------------------------------
def test_decode_scores_with_objectness_times_best_class():
    (box, score), = _decode(_blk(_row(100, 100, 40, 80, obj=0.8, cls0=0.5, cls1=0.9)))
    assert score == pytest.approx(0.72)
    assert box == BBox(80, 60, 40, 80)


def test_decode_drops_rows_below_confidence():
    blk = _blk(_row(100, 100, 40, 80, obj=0.1), _row(500, 500, 40, 80, obj=0.9))
    result = _decode(blk)
    assert len(result) == 1
    assert result[0][0].x == pytest.approx(480)


def test_decode_returns_empty_when_nothing_passes():
    assert _decode(_blk(_row(100, 100, 40, 80, obj=0.05))) == []


def test_decode_nms_keeps_best_of_overlapping_boxes():
    blk = _blk(_row(100, 100, 40, 80, obj=0.6), _row(102, 101, 40, 80, obj=0.9))
    result = _decode(blk)
    assert len(result) == 1
    assert result[0][1] == pytest.approx(0.9)


def test_decode_drops_box_nested_inside_higher_scored_box():
    # Low IoU (small box inside a big one), so NMS alone would keep both.
    big = _row(200, 300, 120, 400, obj=0.95)
    small = _row(210, 400, 60, 120, obj=0.3)
    result = _decode(_blk(big, small))
    assert [score for _, score in result] == [pytest.approx(0.95)]


def test_decode_maps_back_to_page_pixels_and_clips():
    # Page 2048x1024 -> scale 0.5. A box hanging off the right edge is clipped.
    blk = _blk(_row(100, 50, 20, 40, obj=0.9), _row(1020, 50, 20, 40, obj=0.9))
    result = sorted(_decode(blk, scale=0.5, size=(2048, 1024)), key=lambda r: r[0].x)
    first, second = (box for box, _ in result)
    assert first == BBox(180, 60, 40, 80)
    assert second.x2 == pytest.approx(2048)
    assert second.width == pytest.approx(28)


def test_decode_drops_tiny_boxes():
    assert _decode(_blk(_row(100, 100, 2, 50, obj=0.9))) == []


# --- seg_to_page_mask -------------------------------------------------------
def _seg(size: int = 1024) -> np.ndarray:
    return np.zeros((1, 1, size, size), dtype=np.float32)


def test_seg_mask_thresholds_probabilities():
    seg = _seg()
    seg[0, 0, 100:200, 300:400] = 0.9   # text
    seg[0, 0, 500:600, 500:600] = 0.2   # below threshold
    mask = seg_to_page_mask(seg, scale=1.0, image_size=(1024, 1024), threshold=0.3)
    assert mask.dtype == np.uint8 and mask.shape == (1024, 1024)
    assert mask[150, 350] == 255
    assert mask[550, 550] == 0
    assert set(np.unique(mask)) == {0, 255}


def test_seg_mask_drops_padding_and_maps_to_page_size():
    # A 2048x1024 page letterboxed to 1024: scale 0.5, the page fills the top
    # 512 input rows; the padding below must not leak into the page mask.
    seg = _seg()
    seg[0, 0, 0:100, 0:50] = 0.9      # top-left of the page
    seg[0, 0, 700:900, :] = 0.9       # padding area
    mask = seg_to_page_mask(seg, scale=0.5, image_size=(2048, 1024), threshold=0.3)
    assert mask.shape == (1024, 2048)
    assert mask[50, 40] == 255           # input (25, 20) -> page (50, 40)
    assert mask[150, 40] == 255
    assert mask[250, 40] == 0
    assert mask[1000, 1000] == 0 and mask[600:, :].max() == 0


# --- reading order / orientation --------------------------------------------
@pytest.mark.parametrize(("box", "expected"), [
    (BBox(0, 0, 40, 120), Orientation.VERTICAL),
    (BBox(0, 0, 120, 40), Orientation.HORIZONTAL),
    (BBox(0, 0, 50, 50), Orientation.HORIZONTAL),
])
def test_orientation_from_box(box, expected):
    assert orientation_from_box(box) is expected


def test_reading_order_is_top_band_first_then_right_to_left():
    left_top, right_top = BBox(100, 10, 40, 40), BBox(800, 20, 40, 40)
    bottom = BBox(900, 700, 40, 40)
    assert sort_reading_order([bottom, left_top, right_top], 1000) == [
        right_top, left_top, bottom]


# --- CTDDetector -------------------------------------------------------------
class _FakeNet:
    def __init__(self, blk: np.ndarray, seg: np.ndarray | None = None) -> None:
        self.blk = blk
        self.seg = seg if seg is not None else np.zeros((1, 1, 1024, 1024), np.float32)
        self.inputs: list[tuple[tuple[int, ...], str]] = []

    def setInput(self, blob, name):  # noqa: N802 - cv2 API
        self.inputs.append((blob.shape, name))

    def forward(self, names):
        assert names == ["blk", "seg"]
        return [self.blk, self.seg]


def test_detector_returns_regions_in_reading_order(monkeypatch):
    blk = _blk(_row(200, 300, 60, 200, obj=0.9),     # left, vertical
               _row(800, 320, 200, 60, obj=0.7))     # right, horizontal
    net = _FakeNet(blk)
    detector = CTDDetector()
    monkeypatch.setattr(detector, "_load", lambda: net)
    regions = detector.detect(Image.new("RGB", (1024, 1024), "white"))

    assert net.inputs == [((1, 3, 1024, 1024), "images")]
    assert [r.id for r in regions] == [0, 1]
    right, left = regions
    assert right.bbox.x > left.bbox.x
    assert right.orientation is Orientation.HORIZONTAL
    assert left.orientation is Orientation.VERTICAL
    assert right.confidence == pytest.approx(0.7)
    assert all(r.kind is RegionKind.DIALOGUE for r in regions)


def test_detect_with_mask_returns_page_sized_text_mask(monkeypatch):
    seg = _seg()
    seg[0, 0, 200:400, 170:230] = 0.95
    net = _FakeNet(_blk(_row(200, 300, 60, 200, obj=0.9)), seg)
    detector = CTDDetector()
    monkeypatch.setattr(detector, "_load", lambda: net)
    # 512x512 page -> scale 2.0; ink at input rows 200-400 -> page rows 100-200.
    regions, mask = detector.detect_with_mask(Image.new("RGB", (512, 512), "white"))

    assert len(regions) == 1
    assert mask.shape == (512, 512)
    assert mask[150, 100] == 255
    assert mask[300, 100] == 0
    assert regions == detector.detect(Image.new("RGB", (512, 512), "white"))


def test_detector_loads_network_once(monkeypatch):
    calls: list[int] = []
    detector = CTDDetector()

    def _load():
        calls.append(1)
        return _FakeNet(_blk(_row(100, 100, 40, 80, obj=0.9)))

    monkeypatch.setattr(detector, "_load", _load)
    page = Image.new("RGB", (300, 300), "white")
    detector.detect(page)
    detector.detect(page)
    assert calls == [1]


def test_detector_without_weights_and_downloads_off_raises(tmp_path):
    detector = CTDDetector(allow_download=False, cache_root=tmp_path)
    with pytest.raises(ModelLoadError, match="turned off"):
        detector.detect(Image.new("RGB", (64, 64), "white"))


def test_detector_rejects_file_opencv_cannot_load(tmp_path):
    # Checksum-valid bytes that are not an ONNX model -> clear ModelLoadError.
    body = b"not an onnx model"
    detector = CTDDetector(cache_root=tmp_path, opener=lambda url: io.BytesIO(body))
    detector.weights = WeightSpec(name="Fake CTD", filename="fake.onnx",
                                  subdir="detection", url="https://example.invalid/x",
                                  sha256=hashlib.sha256(body).hexdigest(),
                                  size_bytes=len(body))
    with pytest.raises(ModelLoadError, match="Could not load CTD"):
        detector.detect(Image.new("RGB", (64, 64), "white"))


def test_download_notice_only_when_a_download_will_happen(tmp_path):
    assert "first run" in CTDDetector(cache_root=tmp_path).download_notice()
    assert CTDDetector(cache_root=tmp_path, allow_download=False).download_notice() is None

    cached = CTDDetector(cache_root=tmp_path)
    path = tmp_path / "detection" / cached.weights.filename
    path.parent.mkdir(parents=True)
    with path.open("wb") as fh:
        fh.truncate(cached.weights.size_bytes)
    assert cached.download_notice() is None
