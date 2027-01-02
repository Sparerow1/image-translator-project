# image-translator

Open-source desktop app (PySide6) that visually translates **Japanese manga**
into **English** or **Chinese (Simplified)**.

It runs on **upstream pre-trained models** and two of our own: the text reader
**Inksight OCR** (the default once its weights file is installed, MangaOCR until then) and
the text detector **Inksight 4**, which can be chosen in Settings. Our weights are not
published yet and are for **non-commercial / research use only**.

| Stage | Default | Fallback |
|-------|---------|----------|
| Detection | CTD | "Basic": OpenCV speech-bubble detector (no download) |
| OCR | Inksight OCR | MangaOCR |
| Restoration | big-LaMa (anime-manga) | OpenCV inpaint (no weights) |
| Translation | `auto`: Sakura (→ZH) / Ollama (→EN), or Claude / OpenAI | — |

## The app (`image_translator/`)

Backend layers (`models`, `compute`, `registry`, `providers`, `pipeline`,
`translation`, `rag`, `typeset`, `services`) are Qt-free; the `ui` layer drives
them off the GUI thread. The pipeline is
**detect → crop → ocr → translate (one call per page + optional review, RAG) → [review] → restore →
typeset → export**.

### Install

```bash
pip install -e .[app-all,dev]   # UI + RAG + cloud LLMs + MangaOCR + test tools
# optional extras: [restore] (torch, for LaMa) [local-llm] (Ollama, transformers)
```

Or install everything the app uses with:

```bash
pip install -r requirements.txt
```

On Linux the Qt runtime needs system GL libraries:
`sudo apt-get install -y libegl1 libgl1 libxkbcommon0`.

### Run

```bash
python -m image_translator        # or: image-translator, or ./run-image-translator.sh
```

Pick a target language (EN/ZH; the source is always Japanese) and a series
name, import 1–10 PNG/JPG pages, and translate. Enable *Review before render*
in Settings to edit OCR/translation and per-region SFX before typesetting. API
keys are stored in the OS keyring.

**Translation** sends each page to the model in one call, so it sees the
whole scene. *Translation review pass* in Settings adds one check per page
that retries the bubbles it flags (`auto`: on for Claude/OpenAI, off for
local models, to keep them fast).

**Glossary:** each series keeps a glossary of names and terms that every page
must use. After a job, a banner shows new suggestions to approve; Settings →
*Series Glossary…* lets you review, edit, add or delete entries.

**Model downloads:** the CTD text detector (~95 MB) and the big-LaMa
inpainting model (~206 MB) download on the first job, from their original
sources, and are checksum-verified; none of them is bundled.
Sources and licenses: **[THIRD_PARTY_MODELS.md](THIRD_PARTY_MODELS.md)**.
Turn this off in Settings → "Download models on first use".

**Runs without model downloads:** if the CTD or LaMa weights aren't
available, the pipeline automatically falls back to the built-in weightless
**OpenCV** detection (called **Basic** in Settings) and inpainting and shows a note instead of failing.
OCR needs Inksight OCR (`[ocr]` and its weights file) or MangaOCR (`[ocr-manga]`). Translation needs a configured
provider (a local server or a cloud API key); without one, regions are flagged
for review rather than failing the job. See
**[docs/features/offline-fallback.md](docs/features/offline-fallback.md)**.

**Fonts:** no fonts are bundled; translations use an installed font.
Chinese translations, and Japanese and Chinese text in the app's windows, need
a CJK font. Windows always has one, and WSL uses the Windows ones. On other
Linux systems, install one, e.g. `sudo apt install fonts-noto-cjk`. If none is
found, the app says so. To use
a font of your choice, put it in `image_translator/resources/fonts/`.

**Check an installation:** `python -m image_translator --self-check [PAGE]` tests each
part and says what is missing.

### Release package

`release/build.py` builds a Linux package that needs no Python. None is published yet.
See **[docs/features/release-package.md](docs/features/release-package.md)**.

### Test

```bash
pytest                 # unit + integration + e2e (offscreen Qt)
pytest -m "not e2e"    # fast loop (no UI)
ruff check .
```

Tests run offline with fake providers (no model weights, no network). e2e UI
tests use `pytest-qt` with `QT_QPA_PLATFORM=offscreen`. Tests that need a real
page use local images in `samples/ja/` (gitignored) and skip if absent.

Implementation status and per-feature/per-file docs:
**[docs/PROGRESS.md](docs/PROGRESS.md)**, `docs/features/`, `docs/reference/`.

## Plan

Full product spec: **[PLAN.md](PLAN.md)**. Note: it still describes the earlier
manga + manhwa scope and a custom-training track; see `docs/PROGRESS.md` →
"PLAN.md drift" for what changed.

## License

- **Code and docs:** MIT.
- **Inksight model weights:** non-commercial / research use only (CC BY-NC 4.0).
  They were trained on Manga109. The MIT license does not cover them.

Full terms: **[LICENSE](LICENSE)**. Models by others:
[THIRD_PARTY_MODELS.md](THIRD_PARTY_MODELS.md).
