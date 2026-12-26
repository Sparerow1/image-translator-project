"""Unit tests for first-run weight download + SHA-256 verification."""

from __future__ import annotations

import hashlib
import http.client
import io
import urllib.error

import pytest

from image_translator.errors import ModelLoadError
from image_translator.providers import weights
from image_translator.providers.weights import (
    CTD_ONNX,
    WeightSpec,
    ensure_weights,
    is_cached,
    weight_path,
)

PAYLOAD = b"fake-weights-" * 1000


def _spec(payload: bytes = PAYLOAD) -> WeightSpec:
    return WeightSpec(name="Fake", filename="fake.onnx", subdir="detection",
                      url="https://example.invalid/fake.onnx",
                      sha256=hashlib.sha256(payload).hexdigest(),
                      size_bytes=len(payload))


class _Opener:
    """Records calls and serves fixed bytes (or raises) instead of the network."""

    def __init__(self, body: bytes = PAYLOAD, error: Exception | None = None) -> None:
        self.body = body
        self.error = error
        self.calls: list[str] = []

    def __call__(self, url: str):
        self.calls.append(url)
        if self.error is not None:
            raise self.error
        return io.BytesIO(self.body)


def test_ctd_spec_pins_spike_verified_source():
    assert CTD_ONNX.sha256 == (
        "1a86ace74961413cbd650002e7bb4dcec4980ffa21b2f19b86933372071d718f")
    assert CTD_ONNX.size_bytes == 94_669_756
    assert CTD_ONNX.url.startswith("https://github.com/zyddnys/manga-image-translator/")
    assert CTD_ONNX.size_mb == 95


def test_missing_weights_download_and_verify(tmp_path):
    spec, opener = _spec(), _Opener()
    seen: list[tuple[int, int]] = []
    path = ensure_weights(spec, cache_root=tmp_path, opener=opener,
                          progress=lambda done, total: seen.append((done, total)))
    assert path == tmp_path / "detection" / "fake.onnx"
    assert path.read_bytes() == PAYLOAD
    assert opener.calls == [spec.url]
    assert seen[-1] == (len(PAYLOAD), len(PAYLOAD))
    assert not list(path.parent.glob("*.part"))


def test_valid_cached_weights_are_not_downloaded_again(tmp_path):
    spec = _spec()
    ensure_weights(spec, cache_root=tmp_path, opener=_Opener())
    opener = _Opener()
    ensure_weights(spec, cache_root=tmp_path, opener=opener)
    assert opener.calls == []


def test_corrupt_cached_weights_are_replaced(tmp_path):
    spec = _spec()
    path = weight_path(spec, tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"x" * len(PAYLOAD))  # right size, wrong hash
    opener = _Opener()
    ensure_weights(spec, cache_root=tmp_path, opener=opener)
    assert opener.calls == [spec.url]
    assert path.read_bytes() == PAYLOAD


def test_checksum_mismatch_raises_and_leaves_no_file(tmp_path):
    spec = _spec()
    with pytest.raises(ModelLoadError, match="checksum"):
        ensure_weights(spec, cache_root=tmp_path, opener=_Opener(body=b"tampered"))
    folder = tmp_path / "detection"
    assert not (folder / "fake.onnx").exists()
    assert not list(folder.glob("*.part"))


@pytest.mark.parametrize("error", [
    urllib.error.URLError("offline"), TimeoutError("slow"), OSError("disk")])
def test_download_failure_raises_model_load_error(tmp_path, error):
    with pytest.raises(ModelLoadError, match="Could not download"):
        ensure_weights(_spec(), cache_root=tmp_path, opener=_Opener(error=error))
    assert not list((tmp_path / "detection").glob("*"))


class _DropsMidStream(io.BytesIO):
    """A response whose connection drops after the first chunk."""

    def __init__(self) -> None:
        super().__init__(PAYLOAD)
        self._reads = 0

    def read(self, size=-1):
        self._reads += 1
        if self._reads > 1:
            raise http.client.IncompleteRead(b"", len(PAYLOAD))
        return super().read(16)


def test_connection_dropped_mid_download_raises_and_cleans_up(tmp_path):
    """Regression: IncompleteRead escaped as a non-ModelLoadError, leaving .part."""
    with pytest.raises(ModelLoadError, match="Could not download"):
        ensure_weights(_spec(), cache_root=tmp_path,
                       opener=lambda url: _DropsMidStream())
    assert not list((tmp_path / "detection").glob("*"))


def test_unwritable_cache_raises_model_load_error(tmp_path):
    blocker = tmp_path / "detection"
    blocker.write_text("a file where the folder should be")
    with pytest.raises(ModelLoadError):
        ensure_weights(_spec(), cache_root=tmp_path, opener=_Opener())


def test_downloads_disabled_raises_without_network(tmp_path):
    opener = _Opener()
    with pytest.raises(ModelLoadError, match="turned off"):
        ensure_weights(_spec(), allow_download=False, cache_root=tmp_path,
                       opener=opener)
    assert opener.calls == []


def test_downloads_disabled_still_uses_valid_cache(tmp_path):
    spec = _spec()
    ensure_weights(spec, cache_root=tmp_path, opener=_Opener())
    path = ensure_weights(spec, allow_download=False, cache_root=tmp_path)
    assert path.read_bytes() == PAYLOAD


def test_is_cached_checks_presence_and_size(tmp_path):
    spec = _spec()
    assert not is_cached(spec, tmp_path)
    path = weight_path(spec, tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"short")
    assert not is_cached(spec, tmp_path)
    path.write_bytes(PAYLOAD)
    assert is_cached(spec, tmp_path)


def test_default_opener_is_blocked_in_tests(tmp_path):
    with pytest.raises(ModelLoadError, match="network disabled"):
        ensure_weights(_spec(), cache_root=tmp_path)


def test_big_lama_spec_pins_spike_verified_source():
    from image_translator.providers.weights import BIG_LAMA_MANGA

    assert BIG_LAMA_MANGA.sha256 == (
        "479d3afdcb7ed2fd944ed4ebcc39ca45b33491f0f2e43eb1000bd623cfb41823")
    assert BIG_LAMA_MANGA.size_bytes == 205_717_870
    assert BIG_LAMA_MANGA.url.startswith(
        "https://github.com/Sanster/models/releases/download/AnimeMangaInpainting/")
    assert BIG_LAMA_MANGA.subdir == "restoration"


# --- weights shipped with the release package -------------------------------
@pytest.fixture
def bundled(tmp_path, monkeypatch):
    """The path where a package would ship the fake weights (not written yet)."""
    monkeypatch.setattr(weights, "BUNDLED_MODELS_DIR", tmp_path / "bundled")
    path = tmp_path / "bundled" / "detection" / "fake.onnx"
    path.parent.mkdir(parents=True)
    return path


def test_bundled_weights_are_used_without_a_download(bundled, tmp_path):
    bundled.write_bytes(PAYLOAD)
    opener = _Opener()
    assert is_cached(_spec(), tmp_path / "cache")
    assert ensure_weights(_spec(), cache_root=tmp_path / "cache", opener=opener) == bundled
    assert not opener.calls


def test_damaged_bundled_weights_are_ignored_and_kept(bundled, tmp_path):
    damaged = b"x" * len(PAYLOAD)
    bundled.write_bytes(damaged)
    path = ensure_weights(_spec(), cache_root=tmp_path / "cache", opener=_Opener())
    assert path == tmp_path / "cache" / "detection" / "fake.onnx"
    assert bundled.read_bytes() == damaged
