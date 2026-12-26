"""Build the release package for the system this runs on.

    python release/build.py --weights det-v4-round06.onnx --out ../image-translator-runs/package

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
import tempfile
from importlib.metadata import Distribution, distributions
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LICENCES = ROOT / "release/licenses"
sys.path.insert(0, str(ROOT))

from image_translator import __version__  # noqa: E402
from image_translator.providers.weights import (  # noqa: E402
    DET_V4_ONNX,
    sha256_of,
    weight_path,
)

# Installed for the build only, so not in the package.
BUILD_TOOLS = {"pyinstaller", "pyinstaller-hooks-contrib", "altgraph", "setuptools", "pip",
               "wheel", "uv", "pytest", "pytest-qt", "pluggy", "iniconfig", "fonttools"}
# Libraries whose own files don't include their licence.
MISSING_TEXTS = {"pyside6-essentials": ("LGPL-3", "GPL-3"), "shiboken6": ("LGPL-3", "GPL-3"),
                 "tokenizers": ("Apache-2.0",)}
LICENCE_FILE = re.compile(r"(licen[cs]e|notice|copying)", re.IGNORECASE)
LICENCE_SUFFIXES = {"", ".txt", ".md", ".rst", ".apache", ".bsd", ".mit"}
LICENCE_INTRO = """Libraries included in this package, each with its licence.

Qt (PySide6, shiboken6) is used under the LGPL version 3. Its libraries are separate
files in the "_internal" folder and can be replaced with your own build. Source code:
https://download.qt.io/official_releases/QtForPython/ and https://code.qt.io/

The Linux package also has copies of common system libraries from the computer it was
built on (such as X11, and GLib under the LGPL version 2.1, whose text is at the end).
Their source code is available from the Linux distribution: https://packages.ubuntu.com/
"""
WEIGHT_SUFFIXES = {".onnx", ".pt", ".pth", ".safetensors"}


def check_weights(path: Path) -> Path:
    """Return ``path`` if it is the released Inksight 4 file; exit otherwise."""
    if not path.is_file():
        raise SystemExit(f"Inksight 4 weights not found: {path}")
    if sha256_of(path) != DET_V4_ONNX.sha256:
        raise SystemExit(f"{path} is not the released Inksight 4 file")
    if path.name != DET_V4_ONNX.filename:
        raise SystemExit(f"The weights file must be named {DET_V4_ONNX.filename}")
    return path


def check_contents(app: Path) -> None:
    """Refuse a package with other weights (D3) or without the licence files (D12)."""
    weights = [p.name for p in app.rglob("*") if p.suffix in WEIGHT_SUFFIXES]
    if weights != [DET_V4_ONNX.filename]:
        raise SystemExit(f"The package must hold only {DET_V4_ONNX.filename}, found {weights}")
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
             if file.suffix.lower() in LICENCE_SUFFIXES
             and (LICENCE_FILE.match(file.name) or "licenses" in file.parts)]
    texts += [(LICENCES / f"{licence}.txt").read_text(encoding="utf-8")
              for licence in MISSING_TEXTS.get(name, ())]
    if not any(text.strip() for text in texts):
        raise SystemExit(f"No licence text found for {name}: add it to MISSING_TEXTS")
    return texts


def add_licences(app: Path) -> None:
    """Copy our licence and write out those of every bundled library."""
    for name in ("LICENSE", "THIRD_PARTY_MODELS.md"):
        shutil.copy(ROOT / name, app / name)
    parts = [LICENCE_INTRO]
    for dist in sorted(distributions(), key=lambda d: d.metadata["Name"].lower()):
        if dist.metadata["Name"].lower().replace("_", "-") in BUILD_TOOLS:
            continue
        parts += [f"{'=' * 79}\n{dist.metadata['Name']} {dist.version}\n{'=' * 79}",
                  *licence_texts(dist)]
    parts += [f"{'=' * 79}\nLGPL version 2.1\n{'=' * 79}",
              (LICENCES / "LGPL-2.1.txt").read_text(encoding="utf-8")]
    (app / "THIRD_PARTY_LICENSES.txt").write_text("\n\n".join(parts), encoding="utf-8")


def main() -> None:
    """Build, check and archive the package."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=weight_path(DET_V4_ONNX))
    parser.add_argument("--out", type=Path, required=True, help="folder for the archive")
    parser.add_argument("--work", type=Path, help="build folder to keep (default: temporary)")
    parser.add_argument("--page", type=Path, help="also run the packaged app on this page")
    args = parser.parse_args()
    weights = check_weights(args.weights.resolve())

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        work = (args.work or Path(temp)).resolve()
        subprocess.run(
            [sys.executable, "-m", "PyInstaller", "--noconfirm", "--log-level=WARN",
             f"--distpath={work / 'dist'}", f"--workpath={work / 'build'}",
             str(ROOT / "release/image_translator.spec")],
            check=True, cwd=work, env={**os.environ, "INKSIGHT_WEIGHTS": str(weights)})
        app = work / "dist/image-translator"
        add_licences(app)
        check_contents(app)
        exe = app / ("image-translator.exe" if sys.platform == "win32" else "image-translator")
        page = [str(args.page.resolve())] if args.page else []
        # From another folder, so nothing is picked up from the source tree.
        subprocess.run([str(exe), "--self-check", *page], check=True, cwd=temp)

        args.out.mkdir(parents=True, exist_ok=True)
        kind = "zip" if sys.platform == "win32" else "gztar"
        archive = shutil.make_archive(str(args.out.resolve() / package_name()), kind,
                                      root_dir=app.parent, base_dir=app.name)
    print(f"{archive}  {Path(archive).stat().st_size / 1e6:.0f} MB  sha256 "
          f"{sha256_of(Path(archive))}")


if __name__ == "__main__":
    main()
