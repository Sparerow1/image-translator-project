"""Unit tests for our own detector in the app (det-v4), with a fake network.

The real weights are only checked in ``tests/integration/test_det_v4_real.py``.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
from PIL import Image

from image_translator.errors import ModelLoadError
from image_translator.models.enums import Orientation
from image_translator.models.geometry import BBox
from image_translator.pipeline.cropper import build_restoration_mask
from image_translator.providers.detection import DetV4Detector, has_mask_ink
from image_translator.providers.text_net import STRIDES, prepare_page, to_page
from image_translator.providers.weights import WeightSpec, ensure_weights

SIZE = 1024   # a 1024 px page is fed to the network unscaled


class _FakeNet:
    """Predicts ``boxes`` (page pixels, on the stride-8 level) and ``ink`` areas."""

    def __init__(self, boxes, ink, score=0.9):
        self.inputs = []
        self.out = {"mask": np.zeros((1, 1, SIZE, SIZE), np.float32)}
        for s in STRIDES:
            n = SIZE // s
            self.out[f"score_{s}"] = np.zeros((1, 1, n, n), np.float32)
            self.out[f"centerness_{s}"] = np.ones((1, 1, n, n), np.float32)
            self.out[f"distance_{s}"] = np.zeros((1, 4, n, n), np.float32)
        for x0, y0, x1, y1 in boxes:
            gx, gy = (x0 + x1) // 2 // 8, (y0 + y1) // 2 // 8
            px, py = (gx + 0.5) * 8, (gy + 0.5) * 8
            self.out["score_8"][0, 0, gy, gx] = score
            self.out["distance_8"][0, :, gy, gx] = (px - x0, py - y0, x1 - px, y1 - py)
        for x0, y0, x1, y1 in ink:
            self.out["mask"][0, 0, y0:y1, x0:x1] = 0.9

    def setInput(self, blob, name):  # noqa: N802 - cv2 API
        self.inputs.append((blob.shape, blob.dtype, name))

    def forward(self, names):
        return [self.out[n] for n in names]


def _detector(monkeypatch, net, **kwargs) -> DetV4Detector:
    detector = DetV4Detector(**kwargs)
    monkeypatch.setattr(detector, "_load", lambda: net)
    return detector


PAGE = Image.new("RGB", (SIZE, SIZE), "white")
LEFT, RIGHT = (100, 100, 160, 300), (700, 120, 900, 180)


def test_regions_and_mask_come_back_in_reading_order(monkeypatch):
    net = _FakeNet([LEFT, RIGHT], ink=[(110, 110, 150, 290), (710, 130, 890, 170)])
    regions, mask = _detector(monkeypatch, net).detect_with_mask(PAGE)
    assert net.inputs == [((1, 1, SIZE, SIZE), np.float32, "gray")]
    right, left = regions
    assert [r.id for r in regions] == [0, 1]
    assert (right.bbox.x, right.bbox.y, right.bbox.x2, right.bbox.y2) == pytest.approx(RIGHT)
    assert (left.bbox.x, left.bbox.y, left.bbox.x2, left.bbox.y2) == pytest.approx(LEFT)
    assert right.orientation is Orientation.HORIZONTAL
    assert left.orientation is Orientation.VERTICAL
    assert left.confidence == pytest.approx(0.9 ** 0.5)
    assert mask.shape == (SIZE, SIZE) and set(np.unique(mask)) == {0, 255}
    assert mask[200, 130] == 255 and mask[500, 500] == 0


def test_reading_order_is_not_the_network_order(monkeypatch):
    # The network lists boxes top to bottom, left to right; readers go right to left.
    boxes = [(100, 100, 160, 200), (700, 110, 760, 210), (400, 800, 460, 900)]
    regions, _ = _detector(monkeypatch, _FakeNet(boxes, ink=boxes)).detect_with_mask(PAGE)
    assert [round(r.bbox.x) for r in regions] == [700, 100, 400]


@pytest.mark.parametrize(("score", "found"), [(0.29, 0), (0.31, 1)])
def test_default_score_threshold(monkeypatch, score, found):
    net = _FakeNet([LEFT], ink=[LEFT], score=score)
    assert len(_detector(monkeypatch, net).detect(PAGE)) == found


def test_default_mask_threshold(monkeypatch):
    net = _FakeNet([LEFT], ink=[])
    net.out["mask"][0, 0, 100:300, 100:130] = 0.51
    net.out["mask"][0, 0, 100:300, 130:160] = 0.49
    _, mask = _detector(monkeypatch, net).detect_with_mask(PAGE)
    assert mask[200, 110] == 255 and mask[200, 150] == 0


def test_mask_padding_is_cut_off(monkeypatch):
    # 1000 px wide: the network sees 24 px of white padding on the right.
    net = _FakeNet([], ink=[(1000, 0, 1024, 1024), (500, 500, 510, 510)])
    _, mask = _detector(monkeypatch, net).detect_with_mask(Image.new("RGB", (1000, 1024)))
    assert mask.shape == (1024, 1000)
    assert mask[:, 990:].max() == 0
    ys, xs = np.nonzero(mask)
    assert (xs.min(), xs.max(), ys.min(), ys.max()) == (500, 509, 500, 509)


@pytest.mark.parametrize("size", [(1, 4096), (4096, 1)])
def test_one_pixel_wide_image_does_not_crash(size):
    prepared = prepare_page(np.zeros(size[::-1], np.uint8))
    none = np.zeros((0, 4), np.float32)
    found = to_page(prepared, none, np.zeros(0, np.float32), np.zeros_like(prepared.image))
    assert found.mask.shape == size[::-1]


def test_box_without_marked_letters_is_dropped(monkeypatch):
    # Regression for the patterned dress: the app erases a box without mask ink whole.
    net = _FakeNet([LEFT, RIGHT], ink=[(110, 110, 150, 290)])
    regions, mask = _detector(monkeypatch, net).detect_with_mask(PAGE)
    assert [r.bbox.x for r in regions] == pytest.approx([LEFT[0]])
    erased = np.asarray(build_restoration_mask(PAGE, regions, mask)) > 0
    assert not erased[RIGHT[1]:RIGHT[3], RIGHT[0]:RIGHT[2]].any()


@pytest.mark.parametrize("pixels", [0, 7, 8])
@pytest.mark.parametrize("at", [(20, 10), (60, 40)])   # first and last pixel of the box
def test_has_mask_ink_agrees_with_the_erase_step(pixels, at):
    # The erase step keeps the rest of the box only when has_mask_ink says so.
    box = BBox(20, 10, 40, 30)
    mask = np.zeros((80, 100), np.uint8)
    x, y = at
    step = 1 if x == 20 else -1
    mask[y, [x + step * i for i in range(pixels)]] = 255
    from image_translator.models.regions import TextRegion

    erased = np.asarray(build_restoration_mask(
        Image.new("L", (100, 80)), [TextRegion(id=0, bbox=box)], mask)) > 0
    whole = bool(erased.sum() == 41 * 31)
    assert has_mask_ink(box, mask) is (not whole) is (pixels >= 8)


def test_network_is_loaded_once(monkeypatch):
    calls = []
    detector = DetV4Detector()
    monkeypatch.setattr(detector, "_load",
                        lambda: calls.append(1) or _FakeNet([LEFT], ink=[LEFT]))
    detector.detect(PAGE)
    detector.detect(PAGE)
    assert calls == [1]


def test_missing_weights_say_where_the_file_goes(tmp_path):
    detector = DetV4Detector(cache_root=tmp_path)
    assert not DetV4Detector.is_installed(tmp_path)
    with pytest.raises(ModelLoadError, match="det-v4-round06.onnx"):
        detector.detect(PAGE)


def test_wrong_file_without_a_download_is_reported_and_kept(tmp_path):
    spec = WeightSpec("X", "x.onnx", "detection", "", hashlib.sha256(b"right").hexdigest(), 5)
    path = tmp_path / "detection" / "x.onnx"
    path.parent.mkdir()
    path.write_bytes(b"wrong")
    with pytest.raises(ModelLoadError, match="not the expected"):
        ensure_weights(spec, cache_root=tmp_path)
    assert path.read_bytes() == b"wrong"
    path.write_bytes(b"right")
    assert ensure_weights(spec, cache_root=tmp_path) == path


def test_file_opencv_cannot_load_is_a_model_load_error(tmp_path):
    body = b"not an onnx model"
    detector = DetV4Detector(cache_root=tmp_path)
    detector.weights = WeightSpec("X", "x.onnx", "detection", "",
                                  hashlib.sha256(body).hexdigest(), len(body))
    (tmp_path / "detection").mkdir()
    (tmp_path / "detection" / "x.onnx").write_bytes(body)
    with pytest.raises(ModelLoadError, match="Could not load Inksight 4"):
        detector.detect(PAGE)
