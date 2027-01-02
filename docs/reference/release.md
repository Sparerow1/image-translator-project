# `release/`

Build scripts for the release package; not part of the app. Feature:
`docs/features/release-package.md`.

## `build.py`

Builds, checks and archives the package. `main()` takes `--out` (required),
`--models`, `--work` (keep the build folder) and `--page` (also run the packaged app
on this page). Every check raises `SystemExit` with the reason.

- `OUR_WEIGHTS`: Inksight 4 and Inksight OCR.
- `check_weights(models) -> list[Path]`: both released files in a folder (`None`: the model
  cache), by name and SHA-256.
- `check_contents(app)`: exactly our two model files, no GPL-only library, a notice
  for every Rust crate, and the three licence files.
- `package_name() -> str`: archive name without its suffix.
- `licence_texts(dist) -> list[str]`: licences of an installed library, plus those in
  `MISSING_TEXTS` and `licenses/<name>-parts.txt`. Raises if there is none.
- `system_licences(libraries) -> dict[str, str]`: copyright file of the Debian/Ubuntu
  package each system library came from. Raises if it belongs to none.
- `python_licence() -> str`, `python_library_licences(flags) -> dict[str, str]`: licence
  of Python, and of the libraries linked into it (`flags` is Python's `MODLIBS`). The
  second raises on a library missing from `PYTHON_LIBRARIES`.
- `add_licences(app, system_libraries)`: writes `THIRD_PARTY_LICENSES.txt` and copies
  `LICENSE` and `THIRD_PARTY_MODELS.md`.
- `make_archive(app, target) -> Path`: `.tar.gz` without the builder's user name; `.zip`
  on Windows.

## `rust_notices.py`

Writes `licenses/rust-crates.txt` from the source packages on crates.io (needs a
network connection, about 40 seconds). Crates come from the compiled libraries, their
SBOMs and each `Cargo.lock`.

- `crates_in(library) -> set[Crate]`: crates a compiled library mentions.
- `crates_in_lock(text, package, test_only) -> set[Crate]`: dependencies at any depth,
  without those in `test_only`.
- `test_only_dependencies(manifest) -> set[str]`: dependencies only the tests use.
- `listed_crates(notices) -> set[Crate]`: crates a notices file covers.
- `fetch(url) -> bytes`: download.
- `notices(crates, standard) -> str`: the file's text, each licence text once. Raises on
  a GPL-only crate or one without a licence text.

## `image_translator.spec`, `launch.py`

PyInstaller recipe (what is added, and left out through `UNWANTED`) and the packaged
app's start script.
