---
name: pyside6-ui
description: Write good PySide6 code for this Japanese manga translator desktop app — main window, image canvas with region overlays, job queue, settings, review editor, threading with QThread/signals, and Qt-specific patterns. Use whenever creating or editing any PySide6/Qt widget, window, dialog, or threading code.
---

# PySide6 UI (Image Translator)

This app's UI (per `PLAN.md`) is `MainWindow` composed of `ImageCanvas`,
`JobQueue`, `Settings`, and `ReviewPanel`. This skill covers Qt-specific
patterns for building and extending those. General Python style lives in
`python-code-quality`; pipeline/backend wiring lives in `python-backend`;
visual/UX decisions live in `translator-ui-design`.

## Project structure for the app package

```
src/image_translator/
├── __main__.py
├── app.py                # QApplication setup, theme, entry point
├── ui/
│   ├── main_window.py     # MainWindow: layout, menu, status bar
│   ├── image_canvas.py    # ImageCanvas: image view + region overlays
│   ├── job_queue.py        # JobQueue widget/model
│   ├── review_panel.py    # ReviewPanel: per-region edit UI
│   ├── settings_dialog.py
│   └── widgets/            # small reusable widgets
├── services/                # pipeline calls, file IO — see python-backend
├── models/                   # dataclasses / QAbstractItemModel subclasses
└── config.py
```

- One window/dialog/major-widget class per file.
- Widgets never import model libraries directly — only from
  `services/`/the model registry interfaces.

## Rule #1: never block the GUI thread

All pipeline work (detection, OCR, translation, restoration, typesetting,
model loading) is heavy and must run off the main thread via `QThread` +
signals — never `time.sleep`, synchronous network calls, or model inference
directly in a slot connected to a UI action.

```python
from PySide6.QtCore import QObject, QThread, Signal, Slot

class PipelineWorker(QObject):
    progress = Signal(int, str)          # percent, stage name
    region_ready = Signal(object)         # a TranslatedRegion
    finished = Signal(object)             # final result / output path
    failed = Signal(str)                  # user-facing error message

    def __init__(self, job: TranslationJob) -> None:
        super().__init__()
        self._job = job
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    @Slot()
    def run(self) -> None:
        try:
            for stage_result in run_pipeline(self._job):
                if self._cancelled:
                    return
                self.progress.emit(stage_result.percent, stage_result.stage)
                if stage_result.region is not None:
                    self.region_ready.emit(stage_result.region)
            self.finished.emit(self._job.output_path)
        except PipelineError as exc:
            self.failed.emit(str(exc))
```

```python
class MainWindow(QMainWindow):
    def _start_job(self, job: TranslationJob) -> None:
        self._thread = QThread(self)
        self._worker = PipelineWorker(job)
        self._worker.moveToThread(self._thread)

        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.region_ready.connect(self._canvas.add_region_preview)
        self._worker.finished.connect(self._on_job_finished)
        self._worker.failed.connect(self._on_job_failed)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.finished.connect(self._cleanup_thread)

        self._set_busy(True)
        self._thread.start()

    def _on_job_failed(self, message: str) -> None:
        self._set_busy(False)
        QMessageBox.critical(self, "Translation failed", message)
```

- Keep a reference to `_thread`/`_worker` on `self` (or a list for multiple
  jobs) — Qt will garbage-collect and silently kill threads otherwise.
- Always provide a **cancel** path for long jobs (1–10 images can still take
  minutes with restoration models).
- Domain exceptions from `python-code-quality` map to `failed.emit(...)`
  messages here — the UI never shows a raw traceback.

## ImageCanvas: image + region overlays

- Render the source/preview image in a `QGraphicsView` /
  `QGraphicsScene` (preferred over raw `QPainter` on a `QLabel` for
  zoom/pan/overlay interactivity).
- Each detected text region is a `QGraphicsRectItem`/custom
  `QGraphicsItem` subclass with:
  - Resize handles (drag corners/edges) — implement via `mousePressEvent`/
    `mouseMoveEvent` on the item, or `QSizeGrip`-style custom handles.
  - A selection state (highlight border) synced with `ReviewPanel`'s
    currently-selected region.
  - A small toggle (e.g. checkbox overlay) for the per-region SFX
    translate/skip flag from `PLAN.md`.
- Vertical JP/KR text regions: store an `orientation: Literal["horizontal",
  "vertical"]` on the region model so `ReviewPanel` and the typeset preview
  render text direction correctly — don't infer orientation from aspect
  ratio alone in the UI; trust the detector/region model.
- Emit a `region_changed: Signal(RegionId, QRectF)` when the user
  drag-resizes, so the backend can re-crop/re-run OCR for that region on
  demand (review mode).

## ReviewPanel

- Bind to the **currently selected region** from `ImageCanvas` (single
  source of truth — don't duplicate selection state).
- Fields: OCR text (editable), translated text (editable), target language,
  SFX toggle, confidence indicator (from QA subagent output per `PLAN.md`).
- Edits should be **non-destructive until applied** — stage edits in a local
  copy, commit via an explicit "Apply"/Enter, so a misclick doesn't lose
  work. Provide undo (`QUndoStack`) for region edits if feasible.

## Settings & paths

- Persist settings via the same `config.py` pattern as
  `python-desktop-app` (`platformdirs.user_config_dir`, JSON/TOML).
- Settings dialog groups: Models (per-stage selection — detector/OCR/
  restorer per `ModelRegistry`), Providers + API keys (stored via
  `keyring`, never shown in plaintext after entry), Languages (target
  only; the source is fixed to Japanese), Review (on/off), SFX (translate/skip default).
- Use `QSettings` only for window geometry/recent files — structured app
  config goes through `config.py`, not `QSettings`, for portability and
  testability.

## Theming & responsiveness

- Respect system light/dark (`QGuiApplication.styleHints()` or a manual
  toggle in Settings).
- Layouts: `QVBoxLayout`/`QHBoxLayout`/`QSplitter` with stretch factors —
  no fixed pixel geometry for the main window; set a sensible `minimumSize`.
- `ImageCanvas` must remain usable down to a reasonable minimum window size
  with the `ReviewPanel`/`JobQueue` collapsible via `QSplitter` or dock
  widgets (`QDockWidget`).

## Error UX

- Catch domain exceptions at the slot boundary; show `QMessageBox` or a
  non-modal status banner — never let an exception cross into Qt's event
  loop unhandled (it can crash the app silently on some platforms).
- Long operations show progress (`QProgressBar` / per-stage status text from
  `PipelineWorker.progress`); destructive actions (clear job, overwrite
  export) get a confirmation dialog.

## Testing hook

- Keep widget construction free of side effects (no file IO / model loading
  in `__init__`) so `pytest-qt` can instantiate widgets in tests. See
  `python-testing` for `qtbot` patterns.

## Anti-patterns

| Avoid | Do instead |
|-------|------------|
| Calling pipeline/model code directly from a button slot | `PipelineWorker` on a `QThread`, connected via signals |
| `QGraphicsItem` subclasses that read global app state | Pass data in via constructor/setters; emit signals up |
| Storing API keys in `QSettings`/JSON | `keyring`, referenced by name only |
| Fixed-size dialogs/windows with pixel geometry | Layouts with stretch + `minimumSize` |
| Swallowing exceptions in slots | Map to `QMessageBox`/status banner via domain exceptions |
