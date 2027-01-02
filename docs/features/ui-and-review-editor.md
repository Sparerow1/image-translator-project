# Desktop UI and review editor

## What it does

The PySide6 desktop shell (`PLAN.md` "Architecture", "Review UI"):

- Import 1–10 PNG/JPG images, pick the target language (ZH/EN) and a series
  name. The source is always Japanese, shown as a fixed "source: JA" label
  (the Manga/Manhwa toggle was removed on 2026-12-09).
- Run translation off the GUI thread with a progress bar and per-region
  overlay previews on the canvas.
- Optional **review editor**: when enabled the run pauses before
  restore/typeset; the user edits OCR text and translation per region, toggles
  per-region SFX, sees confidence/flag indicators, then clicks **Continue**.
- Export the typeset pages. The "Done" status message also shows problems
  the user should know about, e.g. that no installed font can display
  Chinese (see `docs/features/restoration-typesetting.md`).
- Settings dialog: per-stage model dropdowns (from the registry), translation
  provider, **Translation review pass** (`auto` = on for Claude/OpenAI, off
  for local models; or `on`/`off`), API keys (stored via keyring),
  GPU/review/SFX toggles.
- Texts to check show ⚠ in the review editor, with the reasons in the status line: bubbles the
  page review still flags after its one retry, and uncertain OCR readings
  (`docs/features/ocr.md`). In the page list, such pages read "⚠ name (N to check)"; click a page
  to review it. With the review off, only the count in the "Done" message shows.
- Correcting the Japanese text does not translate it again: edit the translation too. To keep
  the original text on the page, clear its translation ("Treat as SFX" doesn't do that).
- **Glossary banner** and **Series Glossary window** (Settings → *Series
  Glossary…*): review suggested names/terms — see
  `docs/features/rag-glossary.md`.

## How it's implemented

- `image_translator/ui/main_window.py` — `MainWindow` composing the splitter
  of `JobQueue | ImageCanvas | ReviewPanel`, controls row, threaded job
  wiring, and the review pause/resume.
- `ui/image_canvas.py` — `ImageCanvas` (QGraphicsView) with selectable,
  drag-movable `RegionItem` overlays (dialogue vs SFX colors); emits
  `region_selected` / `region_changed`.
- `ui/review_panel.py` — `ReviewPanel`; edits are staged and committed on
  **Apply** (non-destructive); flagged regions marked with ⚠.
- `ui/fonts.py` — Japanese and Chinese text in every window. Where the system
  has no font for them (common on Linux and WSL), it loads one at startup, e.g.
  the Windows fonts seen from WSL; with none found, the status bar says so. The
  OCR field prefers Japanese character shapes, the translation field the target
  language's.
- `ui/job_queue.py`, `ui/settings_dialog.py`, `ui/worker.py`
  (`PipelineWorker` QThread), `app.py`, `__main__.py`.
- The UI never imports model libraries directly — it goes through
  `services/` and `ModelRegistry` (backend stays Qt-free).

See `docs/reference/image_translator/ui.md`.

## Configuration

- `AppConfig` (persisted JSON via `platformdirs`); `review_before_render`,
  `translate_sfx`, `compute_prefer_gpu`, `allow_model_downloads` (Settings
  checkbox "Download models on first use"), model/provider selections.
  Saved settings apply to the next job without restarting the app.
- API keys via `keyring_store` (never in config/logs). On boxes with no OS
  keyring backend (common on WSL/headless), Settings still opens and **saving a
  key works**: it's kept in the process environment for the session (an info
  dialog explains it isn't persisted), and reads fall back to the
  `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` env vars — so translation works
  immediately. To persist across launches, set the env var before starting or
  install a keyring backend.

## Testing

- `tests/e2e/test_app_flow.py` (pytest-qt, offscreen): content-type locks
  source language; full import→translate→export with a written file and
  region count > 0; review-pause→continue; a page-review flag shown as ⚠
  in the review list before export; the Settings review-pass choice and its
  save into the service config; reviewing several pages, opening each clicked
  text, and translating again during a pause. `tests/integration/test_unsure_readings.py`:
  which readings are flagged. `tests/e2e/test_glossary_ui.py`: glossary
  window, banner and Settings button. `tests/e2e/test_ui_fonts.py`: Japanese and
  Chinese show as text, not squares; notice when no font is found.
- Run with `QT_QPA_PLATFORM=offscreen` (and system GL libs on
  `LD_LIBRARY_PATH` where not installed — see `docs/PROGRESS.md`).

## Status

Phase 1 shell + Phase 4 review editor + glossary review UI (step 7):
**complete & tested**. PyInstaller packaging remains (see
`docs/PROGRESS.md`).
