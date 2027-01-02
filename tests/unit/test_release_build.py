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
rust = build.rust_notices


@pytest.fixture
def app(tmp_path):
    """A folder with everything a correct package needs."""
    folder = tmp_path / "app"
    folder.mkdir()
    for name in ("LICENSE", "THIRD_PARTY_MODELS.md", "THIRD_PARTY_LICENSES.txt",
                 *(spec.filename for spec in build.OUR_WEIGHTS)):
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


@pytest.mark.parametrize("spec", build.OUR_WEIGHTS, ids=lambda spec: spec.subdir)
def test_package_without_our_weights_is_refused(app, spec):
    (app / spec.filename).unlink()
    with pytest.raises(SystemExit, match="must hold only"):
        build.check_contents(app)


def test_gpl_only_libraries_are_refused(app):
    (app / "libjbig.so.0").write_text("x")
    with pytest.raises(SystemExit, match="libjbig"):
        build.check_contents(app)


def test_recipe_puts_the_weights_where_the_app_looks():
    folder = weights.BUNDLED_MODELS_DIR.relative_to(ROOT).as_posix()
    assert f'(str(path), f"{folder}/{{path.parent.name}}") for path in WEIGHTS' in (
        ROOT / "release/image_translator.spec").read_text()
    for path, spec in zip(map(weights.weight_path, build.OUR_WEIGHTS), build.OUR_WEIGHTS,
                          strict=True):
        assert path.parent.name == spec.subdir


@pytest.mark.parametrize("name", ["LICENSE", "THIRD_PARTY_LICENSES.txt"])
def test_package_without_a_licence_file_is_refused(app, name):
    (app / name).write_text("")
    with pytest.raises(SystemExit, match=name):
        build.check_contents(app)


def test_only_the_released_weights_are_accepted(tmp_path, monkeypatch):
    digest = "2c26b46b68ffc68ff99b453c1d30413413422d706483bfa0f98a5e886266e7ae"   # "foo"
    monkeypatch.setattr(build, "OUR_WEIGHTS", [
        WeightSpec(name, f"{name}.onnx", name, "", digest, 3) for name in ("one", "two")])
    one, two = tmp_path / "one/one.onnx", tmp_path / "two/two.onnx"
    for path in (one, two):   # each file is checked, not only the first
        with pytest.raises(SystemExit, match=f"{path.stem} weights not found"):
            build.check_weights(tmp_path)
        path.parent.mkdir()
        path.write_text("bar")
        with pytest.raises(SystemExit, match=f"not the released {path.stem}"):
            build.check_weights(tmp_path)
        path.write_text("foo")
    assert build.check_weights(tmp_path) == [one, two]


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
    for part in ("HarfBuzz", "PCRE2", "ICU", "UNICODE, INC. LICENSE AGREEMENT"):
        assert part in qt[-1]


@pytest.mark.parametrize("name, part", [
    ("scipy", "SuperLU"), ("scikit_learn", "Chih-Jen Lin"), ("chromadb", "hnswlib"),
    ("opencv-python-headless", "libdrm"), ("torch", "oneDNN")])
def test_code_inside_a_library_gets_its_licence_too(tmp_path, name, part):
    texts = build.licence_texts(_library(tmp_path, name, "main"))
    assert texts[0] == "main" and part in "".join(texts[1:])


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


def test_licences_of_libraries_inside_python_are_collected():
    texts = build.python_library_licences(" ".join(build.PYTHON_LIBRARIES))
    assert set(texts) == {path.stem for path in (build.LICENCES / "python").iterdir()}
    assert "Oracle" in texts["bdb"]


def _binary(crate: str) -> bytes:
    return b"\0\x7f/root/.cargo/registry/src/index.crates.io-1949cf8c/" + crate.encode() + (
        b"/src/lib.rs\0")


def test_rust_code_without_a_notice_stops_the_build(app):
    (app / "good.so").write_bytes(_binary("colored-3.0.0"))
    build.check_contents(app)
    (app / "bad.so").write_bytes(_binary("mystery-crate-1.2.3+4.5"))
    with pytest.raises(SystemExit, match="mystery-crate.*1.2.3.4.5"):
        build.check_contents(app)


def test_lock_file_gives_every_dependency_except_those_for_tests():
    def entry(name, *needs, source='source = "registry+x"'):
        return (f'[[package]]\nname = "{name}"\nversion = "1.0.0"\n{source}\n'
                f"dependencies = {list(needs)}\n")
    lock = (entry("app", "a", "bench", source="") + entry("a", "b 1.0.0") + entry("b", "a")
            + entry("bench", "gpl", source="") + entry("gpl") + entry("unused"))
    skip = {"app": rust.test_only_dependencies(
        {"dependencies": {"a": "1"}, "dev-dependencies": {"a": "1", "bench": "1"}})}
    assert rust.crates_in_lock(lock, "app", skip) == {("a", "1.0.0"), ("b", "1.0.0")}


def test_rust_notices_list_each_text_once_and_can_be_read_back():
    text = rust.notices([(("b", "1.0.0"), "MIT | Bo", ["same"]),
                         (("a", "2.0.0+x"), "Apache-2.0", ["same"]),
                         (("c", "1.0.0"), "ISC", [])], {"ISC": "isc text"})
    assert text.count("same") == 1 and "isc text" in text and "Bo" in text
    assert rust.listed_crates(text) == {("a", "2.0.0+x"), ("b", "1.0.0"), ("c", "1.0.0")}


@pytest.mark.parametrize("licence, texts", [("GPL-2.0", ["x"]), ("Strange-1.0", [])])
def test_rust_crates_under_the_gpl_or_without_a_text_are_refused(licence, texts):
    with pytest.raises(SystemExit, match="bloom"):
        rust.notices([(("bloom", "0.3.2"), licence, texts)], {"MIT": "mit"})


def test_unknown_library_inside_python_stops_the_build():
    with pytest.raises(SystemExit, match="-lgdbm"):
        build.python_library_licences("-lz -lgdbm")


def test_written_licence_file_covers_parts_of_python(app, monkeypatch):
    monkeypatch.setattr(build, "distributions", lambda: [])
    monkeypatch.setattr(build.sys, "platform", "linux")
    monkeypatch.setattr(build.sysconfig, "get_config_var", {"MODLIBS": "-ldb -lm"}.get)
    build.add_licences(app, [])
    text = (app / "THIRD_PARTY_LICENSES.txt").read_text(encoding="utf-8")
    assert "bdb (inside Python)" in text
    assert rust.OUT.read_text(encoding="utf-8") in text
    assert (build.LICENCES / "python/bdb.txt").read_text(encoding="utf-8") in text


def test_build_with_a_python_from_the_home_folder_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "check_weights", lambda models: [])
    monkeypatch.setattr(build.subprocess, "run", lambda *args, **options: pytest.fail("built"))
    monkeypatch.setattr(build.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(build.sys, "base_prefix", str(tmp_path / "python"))
    monkeypatch.setattr(sys, "argv", ["build.py", "--out", str(tmp_path / "out")])
    with pytest.raises(SystemExit, match="home folder"):
        build.main()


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
            if options.get("check"):
                raise subprocess.CalledProcessError(1, command)
            return subprocess.CompletedProcess(command, 1)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setenv("LD_LIBRARY_PATH", "/somewhere")
    monkeypatch.setattr(build.subprocess, "run", run)
    monkeypatch.setattr(build, "check_weights", lambda models: calls.append("weights") or [])
    monkeypatch.setattr(build, "add_licences", lambda app, libraries: None)
    monkeypatch.setattr(build, "check_contents", lambda app: calls.append("contents"))
    monkeypatch.setattr(build.sys, "base_prefix", "/neutral")
    monkeypatch.setattr(sys, "argv", ["build.py", "--work", str(tmp_path / "work"),
                                      "--out", str(tmp_path / "out")])
    if passes:
        build.main()
    else:
        with pytest.raises(subprocess.CalledProcessError):
            build.main()
    assert calls[0] == "weights"
    assert calls[-2] == "contents"
    assert calls[-1][1] == "--self-check"
    assert len(list(tmp_path.glob("out/*"))) == passes
