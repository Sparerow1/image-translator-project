"""Unit tests for the big-LaMa restorer: mask growth, crop planning, and the
crop -> model -> paste-back loop with a fake model (no weights needed).

Real-weight runs live in ``tests/integration/test_lama_real.py``.
"""

from __future__ import annotations

import hashlib
import io

import numpy as np
import pytest
from PIL import Image

from image_translator.errors import ModelLoadError, ProviderUnavailableError
from image_translator.providers.restoration import (
    LaMaMangaRestorer,
    grow_mask,
    plan_crops,
)
from image_translator.providers.weights import BIG_LAMA_MANGA, WeightSpec

torch = pytest.importorskip("torch")


# --- grow_mask ------------------------------------------------------------------
def test_grow_mask_zero_px_only_binarizes():
    mask = np.zeros((20, 20), np.uint8)
    mask[10, 10] = 7
    grown = grow_mask(mask, 0)
    assert set(np.unique(grown)) == {0, 255}
    assert np.count_nonzero(grown) == 1


def test_grow_mask_dilates_by_radius():
    mask = np.zeros((41, 41), np.uint8)
    mask[20, 20] = 255
    grown = grow_mask(mask, 8)
    assert grown[20, 28] == 255 and grown[20, 29] == 0
    assert grown[12, 20] == 255 and grown[11, 20] == 0


# --- plan_crops -----------------------------------------------------------------
def test_plan_crops_empty_mask():
    assert plan_crops(np.zeros((50, 50), np.uint8), margin=10) == []


def test_plan_crops_adds_margin_and_clips_to_page():
    mask = np.zeros((100, 200), np.uint8)
    mask[5:15, 50:60] = 255
    assert plan_crops(mask, margin=10) == [(40, 0, 70, 25)]


def test_plan_crops_keeps_distant_blobs_apart():
    mask = np.zeros((300, 300), np.uint8)
    mask[20:40, 20:40] = 255
    mask[250:270, 250:270] = 255
    assert len(plan_crops(mask, margin=10)) == 2


def test_plan_crops_merges_mostly_overlapping_crops():
    mask = np.zeros((200, 200), np.uint8)
    mask[50:100, 50:60] = 255     # two columns of one bubble, 8 px apart
    mask[50:100, 68:78] = 255
    assert plan_crops(mask, margin=20) == [(30, 30, 98, 120)]


def test_plan_crops_does_not_snowball_diagonal_neighbours():
    # Crops that only touch at a corner would make a much bigger union box.
    mask = np.zeros((400, 400), np.uint8)
    mask[40:100, 40:100] = 255
    mask[130:190, 130:190] = 255
    assert len(plan_crops(mask, margin=20)) == 2


# --- LaMaMangaRestorer with a fake model ----------------------------------------------
class _FakeLama:
    """Stands in for the TorchScript module: fills the hole with mid grey."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[int, ...], tuple[int, ...], float, set]] = []

    def __call__(self, image, mask):
        self.calls.append((tuple(image.shape), tuple(mask.shape),
                           float(image.max()), set(mask.unique().tolist())))
        grey = torch.full_like(image, 0.5)
        return image * (1 - mask) + grey * mask


def _restorer(monkeypatch, **kwargs) -> tuple[LaMaMangaRestorer, _FakeLama]:
    model = _FakeLama()
    restorer = LaMaMangaRestorer(**kwargs)
    monkeypatch.setattr(restorer, "_load", lambda: model)
    return restorer, model


def _page(w=300, h=200) -> Image.Image:
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8))


def _mask(w=300, h=200, box=(100, 80, 140, 120)) -> Image.Image:
    arr = np.zeros((h, w), np.uint8)
    left, top, right, bottom = box
    arr[top:bottom, left:right] = 255
    return Image.fromarray(arr)


def test_inpaint_replaces_masked_pixels_and_keeps_the_rest(monkeypatch):
    restorer, model = _restorer(monkeypatch, mask_dilate_px=4, mask_blur_px=2,
                                crop_margin_px=16)
    page = _page()
    out = np.asarray(restorer.inpaint(page, _mask()))
    src = np.asarray(page)

    assert len(model.calls) == 1
    assert (out[100, 120] == 128).all()                 # inside the hole: model fill
    assert (out[78, 120] == 128).all()                  # grown by mask_dilate_px
    # Beyond dilation + feather the page is untouched.
    untouched = np.ones(src.shape[:2], bool)
    untouched[80 - 4 - 2:120 + 4 + 2, 100 - 4 - 2:140 + 4 + 2] = False
    assert (out[untouched] == src[untouched]).all()


def test_model_gets_padded_normalized_inputs(monkeypatch):
    restorer, model = _restorer(monkeypatch, mask_dilate_px=0, mask_blur_px=0,
                                crop_margin_px=5)
    restorer.inpaint(_page(), _mask(box=(100, 80, 131, 103)))
    (image_shape, mask_shape, image_max, mask_values), = model.calls
    assert image_shape[:2] == (1, 3) and mask_shape[:2] == (1, 1)
    assert image_shape[2] % 8 == 0 and image_shape[3] % 8 == 0
    assert image_shape[2:] == mask_shape[2:]
    assert image_max <= 1.0
    assert mask_values <= {0.0, 1.0}


def test_large_crops_are_scaled_down_to_inpaint_size(monkeypatch):
    restorer, model = _restorer(monkeypatch, mask_dilate_px=0, mask_blur_px=0,
                                crop_margin_px=0, inpaint_size=64)
    out = restorer.inpaint(_page(), _mask(box=(0, 0, 256, 128)))
    (image_shape, *_), = model.calls
    assert max(image_shape[2:]) <= 64 + 7          # scaled, then padded to /8
    assert out.size == (300, 200)


def test_each_crop_is_filled_from_the_page_filled_so_far(monkeypatch):
    # Two far-apart holes -> two crops -> two model calls.
    restorer, model = _restorer(monkeypatch, mask_dilate_px=0, mask_blur_px=0,
                                crop_margin_px=8)
    arr = np.zeros((200, 300), np.uint8)
    arr[10:30, 10:30] = 255
    arr[150:180, 250:280] = 255
    out = np.asarray(restorer.inpaint(_page(), Image.fromarray(arr)))
    assert len(model.calls) == 2
    assert (out[20, 20] == 128).all() and (out[160, 260] == 128).all()


def test_empty_mask_returns_page_without_loading_model(monkeypatch):
    restorer = LaMaMangaRestorer()

    def _no_load():
        raise AssertionError("model should not load for an empty mask")

    monkeypatch.setattr(restorer, "_load", _no_load)
    page = _page()
    out = restorer.inpaint(page, Image.new("L", page.size, 0))
    assert np.array_equal(np.asarray(out), np.asarray(page))


def test_model_loads_once(monkeypatch):
    loads: list[int] = []
    restorer = LaMaMangaRestorer()

    def _load():
        loads.append(1)
        return _FakeLama()

    monkeypatch.setattr(restorer, "_load", _load)
    restorer.inpaint(_page(), _mask())
    restorer.inpaint(_page(), _mask())
    assert loads == [1]


def test_inference_error_becomes_provider_unavailable(monkeypatch):
    restorer = LaMaMangaRestorer()

    def _oom(image, mask):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(restorer, "_load", lambda: _oom)
    with pytest.raises(ProviderUnavailableError, match="out of memory"):
        restorer.inpaint(_page(), _mask())


def test_missing_torch_is_provider_unavailable(monkeypatch, tmp_path):
    import sys

    monkeypatch.setitem(sys.modules, "torch", None)
    restorer = LaMaMangaRestorer(cache_root=tmp_path)
    with pytest.raises(ProviderUnavailableError, match="PyTorch"):
        restorer.inpaint(_page(), _mask())


def test_downloads_off_without_weights_raises_model_load_error(tmp_path):
    restorer = LaMaMangaRestorer(allow_download=False, cache_root=tmp_path)
    with pytest.raises(ModelLoadError, match="turned off"):
        restorer.inpaint(_page(), _mask())


def test_file_that_is_not_torchscript_is_model_load_error(tmp_path):
    body = b"not a torchscript archive"
    restorer = LaMaMangaRestorer(cache_root=tmp_path,
                                 opener=lambda url: io.BytesIO(body))
    restorer.weights = WeightSpec(name="Fake LaMa", filename="fake.pt",
                                  subdir="restoration", url="https://example.invalid/x",
                                  sha256=hashlib.sha256(body).hexdigest(),
                                  size_bytes=len(body))
    with pytest.raises(ModelLoadError, match="Could not load LaMa"):
        restorer.inpaint(_page(), _mask())


def test_download_notice_only_when_a_download_will_happen(tmp_path):
    assert "first run" in LaMaMangaRestorer(cache_root=tmp_path).download_notice()
    assert LaMaMangaRestorer(cache_root=tmp_path,
                             allow_download=False).download_notice() is None
    cached = LaMaMangaRestorer(cache_root=tmp_path)
    path = tmp_path / "restoration" / BIG_LAMA_MANGA.filename
    path.parent.mkdir(parents=True)
    with path.open("wb") as fh:
        fh.truncate(BIG_LAMA_MANGA.size_bytes)
    assert cached.download_notice() is None
