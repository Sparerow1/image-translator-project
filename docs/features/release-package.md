# Release package

## What it does

A folder with the app and everything it needs, so users don't install Python
(roadmap step 9). It holds our Inksight 4 and Inksight OCR weights, `LICENSE`,
`THIRD_PARTY_MODELS.md` and `THIRD_PARTY_LICENSES.txt`. Other people's models are
never included (`docs/DECISIONS.md` D3, D12) and download on first use. CTD stays the
default detector.

- **Linux x86_64:** `image-translator-0.1.0-linux-x86_64.tar.gz`, 723 MB
  (1.8 GB unpacked), CPU only. CUDA would add about 3.5 GB.
- **Windows:** not built yet. PyInstaller can't build for another system, so it has
  to be built on Windows.
- **Not published.** That needs the user's OK.

### Using it

Unpack it and run `./image-translator`. To test an installation, run
`./image-translator --self-check [PAGE]`: it prints one line per part and exits with 1
if any part fails. With a page it also runs the real pipeline, with a stand-in for the
translation.

**X11 desktops** need libraries the package doesn't contain. On Ubuntu:

```bash
sudo apt install libxkbcommon-x11-0 libxcb-cursor0 libxcb-icccm4 libxcb-image0 \
  libxcb-keysyms1 libxcb-render-util0 libxcb-util1 libxcb-xkb1
```

Chinese and Japanese text needs an installed CJK font (D8).

## Building it

1. Get a Python that is **outside your home folder**: its path ends up in the package.
   The notices in `release/licenses/python/` are for python-build-standalone 20250409
   (`uv python install 3.12.10`, with `UV_PYTHON_INSTALL_DIR=/var/tmp/image-translator-python`).
2. Make an environment with it, holding only `release/requirements.txt`.
3. Run, from the repo root (about 6 minutes):

```bash
<env>/bin/python release/build.py --out ../image-translator-runs/package --page samples/ja/101.png
```

The weights come from the model cache, or from a folder laid out like it (`--models`). The build stops if:

- the weights aren't the released file, or another model file got in;
- a GPL-only library got in (Qt's TIFF plugin is left out because it needs `libjbig`);
- a library, a system library, a part of Python or a Rust crate has no licence text;
- the packaged app fails its own self-check.

### When a library changes

`requirements.txt` pins only the direct dependencies, so a new environment can bring
newer versions of the others. To get the same ones again, turn the library headings in the
last package's `THIRD_PARTY_LICENSES.txt` into a `uv pip install -c` constraints file, as done
on 2027-01-01. Published wheels often leave out the licences of code
compiled into them. Those are in `release/licenses/`:

| File | For | When it changes |
|---|---|---|
| `python/` | libraries inside Python | the build stops on an unknown one |
| `rust-crates.txt` | Rust code | the build stops; run `release/rust_notices.py` |
| `qt-*`, `torch-*-intel.txt`, `libdrm.txt`, `*-parts.txt` | C/C++ code in Qt, PyTorch, OpenCV, SciPy and others | **not checked: compare by hand with the source package** |

## How it's implemented

- `release/build.py`, `release/image_translator.spec`, `release/rust_notices.py`,
  `release/launch.py`: `docs/reference/release.md`
- `image_translator/selfcheck.py`: `docs/reference/image_translator/services-ui-and-core.md`
- Finding the included weights: `weights.py`,
  `docs/reference/image_translator/providers.md`

## Testing

- `tests/unit/test_release_build.py`: every reason to stop, the licence texts, the
  archive, and that a failed self-check stops the build.
- `tests/e2e/test_selfcheck.py`: the self-check, including swapped-in fallbacks.
- `tests/unit/test_weights.py`: included weights, also damaged ones.
- The build runs the packaged app itself.

## Status

Linux package rebuilt with Inksight OCR (2027-01-01), not published. It passes its
self-check on a page, and also with an empty model cache (only its own weights). The recipe
was QA-passed on 2026-12-26; the package of that day is kept next to the new one. Not tested: a real X11
desktop, other Linux distributions, saving API keys in the system keyring.
