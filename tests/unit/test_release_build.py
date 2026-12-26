"""Unit tests for the release package's safety checks (release/build.py)."""

from __future__ import annotations

import importlib.util
from importlib.metadata import PathDistribution
from pathlib import Path

import pytest

from image_translator.providers.weights import WeightSpec

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("release_build", ROOT / "release/build.py")
build = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build)


@pytest.fixture
def app(tmp_path):
    """A folder with everything a correct package needs."""
    folder = tmp_path / "app"
    folder.mkdir()
    for name in ("LICENSE", "THIRD_PARTY_MODELS.md", "THIRD_PARTY_LICENSES.txt",
                 build.DET_V4_ONNX.filename):
        (folder / name).write_text("x")
    return folder


def test_complete_package_is_accepted(app):
    build.check_contents(app)


def test_other_peoples_weights_are_refused(app):
    (app / "deep").mkdir()
    (app / "deep/anime-manga-big-lama.pt").write_text("x")
    with pytest.raises(SystemExit, match="must hold only"):
        build.check_contents(app)


@pytest.mark.parametrize("name", ["LICENSE", "THIRD_PARTY_LICENSES.txt"])
def test_package_without_a_licence_file_is_refused(app, name):
    (app / name).write_text("")
    with pytest.raises(SystemExit, match=name):
        build.check_contents(app)


def test_only_the_released_weights_are_accepted(tmp_path, monkeypatch):
    digest = "2c26b46b68ffc68ff99b453c1d30413413422d706483bfa0f98a5e886266e7ae"   # "foo"
    monkeypatch.setattr(build, "DET_V4_ONNX", WeightSpec("X", "x.onnx", "detection", "",
                                                         digest, 3))
    path = tmp_path / "x.onnx"
    with pytest.raises(SystemExit, match="not found"):
        build.check_weights(path)
    path.write_text("bar")
    with pytest.raises(SystemExit, match="not the released"):
        build.check_weights(path)
    path.write_text("foo")
    assert build.check_weights(path) == path


def _library(folder: Path, name: str, licence: str | None) -> PathDistribution:
    info = folder / f"{name}-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n")
    files = [f"{info.name}/METADATA"]
    if licence:
        (info / "LICENSE").write_text(licence)
        files.append(f"{info.name}/LICENSE")
    (info / "RECORD").write_text("".join(f"{file},,\n" for file in files))
    return PathDistribution(info)


def test_licence_texts_are_collected(tmp_path):
    assert build.licence_texts(_library(tmp_path, "lib", "Be nice.")) == ["Be nice."]
    qt = build.licence_texts(_library(tmp_path, "PySide6_Essentials", None))
    assert "LESSER GENERAL PUBLIC LICENSE" in qt[0]


def test_library_without_a_licence_text_stops_the_build(tmp_path):
    with pytest.raises(SystemExit, match="mystery"):
        build.licence_texts(_library(tmp_path, "mystery", None))
