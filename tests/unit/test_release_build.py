"""Unit tests for the release package's safety checks (release/build.py)."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tarfile
from importlib.metadata import PathDistribution
from pathlib import Path

import pytest

from image_translator.providers import weights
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


@pytest.mark.parametrize("name", ["anime-manga-big-lama.pt", "model.safetensors"])
def test_other_peoples_weights_are_refused(app, name):
    (app / "deep").mkdir()
    (app / "deep" / name).write_text("x")
    with pytest.raises(SystemExit, match="must hold only"):
        build.check_contents(app)


def test_package_without_our_weights_is_refused(app):
    (app / build.DET_V4_ONNX.filename).unlink()
    with pytest.raises(SystemExit, match="must hold only"):
        build.check_contents(app)


def test_gpl_only_libraries_are_refused(app):
    (app / "libjbig.so.0").write_text("x")
    with pytest.raises(SystemExit, match="libjbig"):
        build.check_contents(app)


def test_recipe_puts_the_weights_where_the_app_looks():
    folder = (weights.BUNDLED_MODELS_DIR / build.DET_V4_ONNX.subdir).relative_to(ROOT)
    assert f'(WEIGHTS, "{folder.as_posix()}")' in (
        ROOT / "release/image_translator.spec").read_text()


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
    renamed = path.rename(tmp_path / "y.onnx")
    with pytest.raises(SystemExit, match="must be named"):
        build.check_weights(renamed)


def _library(folder: Path, name: str, licence: str | None,
             extra: dict[str, str] | None = None) -> PathDistribution:
    info = folder / f"{name}-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n")
    files = [f"{info.name}/METADATA"]
    for file, text in (extra or {}).items():
        (folder / file).parent.mkdir(exist_ok=True)
        (folder / file).write_text(text)
        files.append(file)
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


def test_unusually_named_licence_files_are_collected_too(tmp_path):
    texts = build.licence_texts(_library(tmp_path, "lib", "main", {
        "lib/ThirdPartyNotices.txt": "others", "lib/LICENSE.mecab": "mecab",
        "lib/license.py": "code"}))
    assert sorted(texts) == ["main", "mecab", "others"]


def test_python_licence_is_found():
    assert "PYTHON SOFTWARE FOUNDATION LICENSE" in build.python_licence()


@pytest.mark.skipif(sys.platform != "linux", reason="uses dpkg")
def test_system_library_of_unknown_origin_stops_the_build(tmp_path):
    with pytest.raises(SystemExit, match="no system package"):
        build.system_licences([str(tmp_path / "libmystery.so")])


@pytest.mark.skipif(sys.platform == "win32", reason="Windows gets a zip")
def test_archive_does_not_name_the_builder(app, tmp_path):
    with tarfile.open(build.make_archive(app, tmp_path / "pkg-1.0")) as tar:
        entries = tar.getmembers()
    assert {(e.uname, e.gname, e.uid, e.gid) for e in entries} == {("root", "root", 0, 0)}
    assert "app/LICENSE" in [e.name for e in entries]


@pytest.mark.parametrize("passes", [True, False])
def test_archive_is_made_only_if_the_packaged_app_passes_its_check(tmp_path, monkeypatch,
                                                                  passes):
    calls = []

    def run(command, **options):
        calls.append(command)
        if "PyInstaller" in command:
            assert "LD_LIBRARY_PATH" not in options["env"]
            app = tmp_path / "work/dist/image-translator"
            app.mkdir(parents=True)
            Path(options["env"]["SYSTEM_LIBRARIES"]).write_text("")
        elif not passes:
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setenv("LD_LIBRARY_PATH", "/somewhere")
    monkeypatch.setattr(build.subprocess, "run", run)
    monkeypatch.setattr(build, "check_weights", lambda path: path)
    monkeypatch.setattr(build, "add_licences", lambda app, libraries: None)
    monkeypatch.setattr(build, "check_contents", lambda app: None)
    monkeypatch.setattr(build.sys, "base_prefix", "/neutral")
    monkeypatch.setattr(sys, "argv", ["build.py", "--work", str(tmp_path / "work"),
                                      "--out", str(tmp_path / "out")])
    if passes:
        build.main()
    else:
        with pytest.raises(subprocess.CalledProcessError):
            build.main()
    assert calls[-1][1] == "--self-check"
    assert len(list(tmp_path.glob("out/*"))) == passes
