"""Build the release package for the system this runs on.

    python release/build.py --out ../image-translator-runs/package

Use an environment with only ``release/requirements.txt`` in it. PyInstaller can't
build for another system, so the Windows package has to be built on Windows.
"""

from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
from importlib.metadata import Distribution, distributions
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LICENCES = ROOT / "release/licenses"
sys.path[:0] = [str(ROOT), str(ROOT / "release")]

import rust_notices  # noqa: E402

from image_translator import __version__  # noqa: E402
from image_translator.providers.weights import (  # noqa: E402
    DET_V4_ONNX,
    INKSIGHT_OCR_ONNX,
    sha256_of,
    weight_path,
)

OUR_WEIGHTS = (DET_V4_ONNX, INKSIGHT_OCR_ONNX)

# Installed for the build only, so not in the package.
BUILD_TOOLS = {"pyinstaller", "pyinstaller-hooks-contrib", "altgraph", "pip",
               "wheel", "uv", "pytest", "pytest-qt", "pluggy", "iniconfig", "fonttools"}
# Libraries whose own files don't include their licence, or that of code inside them.
MISSING_TEXTS = {"pyside6-essentials": ("LGPL-3", "GPL-3", "qt-6.11.1-third-party"),
                 "shiboken6": ("LGPL-3", "GPL-3"),
                 "tokenizers": ("Apache-2.0",),
                 "torch": ("torch-2.12.0-intel",), "opencv-python-headless": ("libdrm",)}
LICENCE_FILE = re.compile(r"(licen[cs]e|notice|copying)", re.IGNORECASE)
# Libraries inside the bundled Linux Python (python-build-standalone 20250409), as the
# linker flags it was built with, and their files in licenses/python. None: part of
# Python's own licence text, the C library, or GCC's runtime (free to include).
PYTHON_LIBRARIES = {
    "-lbz2": "bzip2", "-lffi": "libffi", "-lncursesw": "ncurses", "-lpanelw": "ncurses",
    "-ldb": "bdb", "-lmpdec": "mpdecimal", "-lexpat": "expat", "-lcrypto": "openssl-3",
    "-lssl": "openssl-3", "-llzma": "liblzma", "-lsqlite3": "sqlite", "-ltcl8.6": "tcl",
    "-ltk8.6": "tcl", "-lX11": "libX11", "-lxcb": "libxcb", "-lXau": "libXau",
    "-luuid": "libuuid", "-ledit": "libedit", "-lz": "zlib",
    "-ldl": None, "-lm": None, "-lrt": None, "-l:libatomic.a": None}
CODE_SUFFIXES = {".py", ".pyi", ".pyc", ".so", ".dll", ".pyd", ".h", ".json"}
# Libraries under the GPL alone, which this package can't include.
GPL_ONLY = ("libjbig", "libreadline", "libgdbm")
LICENCE_INTRO = """Libraries included in this package, each with its licence.

Qt (PySide6, shiboken6) is used under the LGPL version 3. Its libraries are separate
files in the "_internal" folder and can be replaced with your own build. Source code:
https://download.qt.io/official_releases/QtForPython/ and https://code.qt.io/

FFmpeg (included with OpenCV) is used under the LGPL version 2.1. Source code:
https://ffmpeg.org/download.html and https://github.com/opencv/opencv-python

The Linux package's Python contains Berkeley DB, whose licence asks for the source code of
the programs that use it: https://github.com/Sparerow1/image-translator-project (this app),
https://www.python.org/downloads/source/ (Python),
https://github.com/astral-sh/python-build-standalone (how that Python is built, with links
to the source code of Berkeley DB and its other libraries) and https://pypi.org/ (the
Python libraries listed below).

The Linux package also has copies of common system libraries from the computer it was
built on. They are listed last, followed by the LGPL version 2.1, which some of them
use. Their source code is available from https://packages.ubuntu.com/
"""
WEIGHT_SUFFIXES = {".onnx", ".pt", ".pth", ".safetensors"}


def check_weights(models: Path | None) -> list[Path]:
    """Our released weights in the folder ``models`` (None: the model cache), or exit."""
    paths = [weight_path(spec, models) for spec in OUR_WEIGHTS]
    for path, spec in zip(paths, OUR_WEIGHTS, strict=True):
        if not path.is_file():
            raise SystemExit(f"{spec.name} weights not found: {path}")
        if sha256_of(path) != spec.sha256:
            raise SystemExit(f"{path} is not the released {spec.name} file")
    return paths


def check_contents(app: Path) -> None:
    """Refuse a package with other weights (D3) or without the licence files (D12)."""
    weights = sorted(p.name for p in app.rglob("*") if p.suffix in WEIGHT_SUFFIXES)
    ours = sorted(spec.filename for spec in OUR_WEIGHTS)
    if weights != ours:
        raise SystemExit(f"The package must hold only {ours}, found {weights}")
    gpl = [p.name for p in app.rglob("*") if p.name.startswith(GPL_ONLY)]
    if gpl:
        raise SystemExit(f"The package must not hold GPL-only libraries, found {gpl}")
    libraries = [p for p in app.rglob("*") if p.suffix in (".so", ".pyd")]
    crates = set().union(*map(rust_notices.crates_in, libraries))
    listed = rust_notices.listed_crates(rust_notices.OUT.read_text(encoding="utf-8"))
    if crates - listed:
        raise SystemExit("Run release/rust_notices.py: no licence for these Rust libraries: "
                         f"{sorted(crates - listed)}")
    for name in ("LICENSE", "THIRD_PARTY_MODELS.md", "THIRD_PARTY_LICENSES.txt"):
        if not (app / name).is_file() or not (app / name).stat().st_size:
            raise SystemExit(f"{name} is missing from the package")


def package_name() -> str:
    """Archive name without its suffix, e.g. ``image-translator-0.1.0-linux-x86_64``."""
    return f"image-translator-{__version__}-{platform.system()}-{platform.machine()}".lower()


def licence_texts(dist: Distribution) -> list[str]:
    """Every licence and notice text of an installed library.

    Exits if there is none: the package must not ship a library without it.
    """
    name = dist.metadata["Name"].lower().replace("_", "-")
    texts = [Path(str(dist.locate_file(file))).read_text(encoding="utf-8", errors="replace")
             for file in dist.files or []
             if file.suffix.lower() not in CODE_SUFFIXES
             and (LICENCE_FILE.search(file.name) or "licenses" in file.parts)]
    texts += [(LICENCES / f"{licence}.txt").read_text(encoding="utf-8")
              for licence in MISSING_TEXTS.get(name, ())]
    parts = LICENCES / f"{name}-parts.txt"   # code inside the library, from its source package
    if parts.is_file():
        texts.append(parts.read_text(encoding="utf-8"))
    if not any(text.strip() for text in texts):
        raise SystemExit(f"No licence text found for {name}: add it to MISSING_TEXTS")
    return texts


def system_licences(libraries: list[str]) -> dict[str, str]:
    """Copyright file of each Debian/Ubuntu package that ``libraries`` came from.

    Exits if a library belongs to no package: its licence would be unknown.
    """
    texts = {}
    for library in libraries:
        path = str(Path(library).resolve())
        # The package may list /lib/x for what is now /usr/lib/x.
        for name in (path, path.removeprefix("/usr")):
            found = subprocess.run(["dpkg", "-S", name], capture_output=True, text=True)
            if found.returncode == 0:
                break
        else:
            raise SystemExit(f"{library} belongs to no system package; unset LD_LIBRARY_PATH?")
        package = found.stdout.split(":")[0]
        texts[package] = Path(f"/usr/share/doc/{package}/copyright").read_text(
            encoding="utf-8", errors="replace")
    return texts


def python_licence() -> str:
    """Licence text of the Python that is bundled."""
    for path in (Path(sysconfig.get_path("stdlib")) / "LICENSE.txt",
                 Path(sys.base_prefix) / "LICENSE.txt"):   # Linux, Windows
        if path.is_file():
            return path.read_text(encoding="utf-8")
    raise SystemExit("Python's LICENSE.txt was not found")


def python_library_licences(flags: str) -> dict[str, str]:
    """Licence text of each library linked into the bundled Python.

    Exits on a library that isn't in :data:`PYTHON_LIBRARIES`.

    Args:
        flags: The linker flags Python was built with (``MODLIBS``).
    """
    unknown = set(flags.split()) - set(PYTHON_LIBRARIES)
    if unknown:
        raise SystemExit(f"Add the licences of these parts of Python: {sorted(unknown)}")
    names = {PYTHON_LIBRARIES[flag] for flag in flags.split()} - {None}
    return {name: (LICENCES / f"python/{name}.txt").read_text(encoding="utf-8")
            for name in sorted(names)}


def _heading(text: str) -> str:
    return f"{'=' * 79}\n{text}\n{'=' * 79}"


def add_licences(app: Path, system_libraries: list[str]) -> None:
    """Copy our licence and write out those of everything bundled."""
    for name in ("LICENSE", "THIRD_PARTY_MODELS.md"):
        shutil.copy(ROOT / name, app / name)
    parts = [LICENCE_INTRO, _heading(f"Python {platform.python_version()}"), python_licence()]
    if sys.platform == "linux":   # Windows: already in Python's own licence file
        for name, text in python_library_licences(sysconfig.get_config_var("MODLIBS")).items():
            parts += [_heading(f"{name} (inside Python)"), text]
    for dist in sorted(distributions(), key=lambda d: d.metadata["Name"].lower()):
        if dist.metadata["Name"].lower().replace("_", "-") in BUILD_TOOLS:
            continue
        parts += [_heading(f"{dist.metadata['Name']} {dist.version}"), *licence_texts(dist)]
    for package, text in sorted(system_licences(system_libraries).items()):
        parts += [_heading(f"{package} (system library)"), text]
    parts += [_heading("Rust libraries"), rust_notices.OUT.read_text(encoding="utf-8")]
    parts += [_heading("LGPL version 2.1"),
              (LICENCES / "LGPL-2.1.txt").read_text(encoding="utf-8")]
    (app / "THIRD_PARTY_LICENSES.txt").write_text("\n\n".join(parts), encoding="utf-8")


def make_archive(app: Path, target: Path) -> Path:
    """Pack ``app`` as ``target`` plus a suffix, without this computer's user name."""
    if sys.platform == "win32":
        return Path(shutil.make_archive(str(target), "zip", app.parent, app.name))

    def anonymous(entry: tarfile.TarInfo) -> tarfile.TarInfo:
        entry.uid = entry.gid = 0
        entry.uname = entry.gname = "root"
        return entry

    archive = target.with_name(target.name + ".tar.gz")
    with tarfile.open(archive, "w:gz", compresslevel=6) as tar:
        tar.add(app, arcname=app.name, filter=anonymous)
    return archive


def main() -> None:
    """Build, check and archive the package."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path,
                        help="folder with detection/ and ocr/ (default: the model cache)")
    parser.add_argument("--out", type=Path, required=True, help="folder for the archive")
    parser.add_argument("--work", type=Path, help="build folder to keep (default: temporary)")
    parser.add_argument("--page", type=Path, help="also run the packaged app on this page")
    args = parser.parse_args()
    weights = check_weights(args.models and args.models.resolve())
    if sys.base_prefix.startswith(str(Path.home())):
        raise SystemExit("This Python is in your home folder, and its path (with your user "
                         "name) would end up in the package. See docs/features/release-package.md")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        work = (args.work or Path(temp)).resolve()
        libraries = work / "system-libraries.txt"
        env = {**os.environ, "INKSIGHT_WEIGHTS": os.pathsep.join(map(str, weights)),
               "SYSTEM_LIBRARIES": str(libraries)}
        env.pop("LD_LIBRARY_PATH", None)   # or the result would depend on this shell
        subprocess.run(
            [sys.executable, "-m", "PyInstaller", "--noconfirm", "--log-level=WARN",
             f"--distpath={work / 'dist'}", f"--workpath={work / 'build'}",
             str(ROOT / "release/image_translator.spec")],
            check=True, cwd=work, env=env)
        app = work / "dist/image-translator"
        add_licences(app, libraries.read_text().splitlines() if sys.platform == "linux" else [])
        check_contents(app)
        exe = app / ("image-translator.exe" if sys.platform == "win32" else "image-translator")
        page = [str(args.page.resolve())] if args.page else []
        # From another folder, so nothing is picked up from the source tree.
        subprocess.run([str(exe), "--self-check", *page], check=True, cwd=temp)

        args.out.mkdir(parents=True, exist_ok=True)
        archive = make_archive(app, args.out.resolve() / package_name())
    print(f"{archive}  {archive.stat().st_size / 1e6:.0f} MB  sha256 {sha256_of(archive)}")


if __name__ == "__main__":
    main()
