# PyInstaller recipe for the release package. Run it through release/build.py,
# which checks the weights first and adds the licence files afterwards.
import os
import re
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

ROOT = Path(SPECPATH).parent  # noqa: F821 - defined by PyInstaller
WEIGHTS = os.environ["INKSIGHT_WEIGHTS"]

datas = [
    (str(ROOT / "image_translator/resources"), "image_translator/resources"),
    (WEIGHTS, "image_translator/resources/models/detection"),
    *collect_data_files("chromadb"),
    *collect_data_files("manga_ocr"),
    *collect_data_files("unidic_lite"),
    *copy_metadata("sentence-transformers", recursive=True),
]
hiddenimports = [
    *collect_submodules("image_translator"),
    # Imported by name at run time, so PyInstaller can't see them.
    *collect_submodules("chromadb", filter=lambda name: ".test" not in name),
    "chromadb_rust_bindings",
    *collect_submodules("sentence_transformers"),
    *collect_submodules("keyring.backends"),
    "fugashi", "unidic_lite",
    # All model code, not only the models used (MangaOCR, and e5 for the glossary):
    # transformers looks a tokenizer up through other models' folders, and a missing
    # one makes e5 fail to load, which the app hides by using a simpler search.
    *collect_submodules("transformers.models"),
]

analysis = Analysis(  # noqa: F821
    [str(ROOT / "release/launch.py")], pathex=[str(ROOT)], datas=datas,
    hiddenimports=hiddenimports, excludes=["tkinter", "matplotlib", "pytest", "IPython"])
# Left out: a stray PyTorch test file (build.py allows no .pt), and Qt's GTK theme
# plugin with the GTK libraries it pulls in from this system.
UNWANTED = re.compile(r"\.pt$|/libqgtk3|^lib(gtk|gdk|atk|atspi|epoxy|cairo|pango)")
analysis.datas = [entry for entry in analysis.datas if not UNWANTED.search(entry[0])]
analysis.binaries = [entry for entry in analysis.binaries if not UNWANTED.search(entry[0])]
exe = EXE(PYZ(analysis.pure), analysis.scripts, exclude_binaries=True,  # noqa: F821
          name="image-translator", console=sys.platform != "win32")
COLLECT(exe, analysis.binaries, analysis.datas, name="image-translator")  # noqa: F821
