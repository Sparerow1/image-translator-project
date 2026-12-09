---
name: python-desktop-app
description: Builds cross-platform Python desktop applications with GUI frameworks, threading, settings, and packaging. Use when creating desktop apps, GUI tools, windowed utilities, PyInstaller builds, or when the user mentions tkinter, CustomTkinter, PyQt, PySide, Flet, desktop GUI, or native window apps in Python.
---

# Python Desktop Application

## Quick start workflow

Copy this checklist and track progress:

```
Task Progress:
- [ ] Step 1: Clarify requirements and pick framework
- [ ] Step 2: Scaffold project layout
- [ ] Step 3: Build UI shell + navigation
- [ ] Step 4: Wire business logic (keep off main thread)
- [ ] Step 5: Add settings, paths, and error UX
- [ ] Step 6: Verify locally on target OS
- [ ] Step 7: Package (if shipping a binary)
```

**Step 1 — Requirements**

Before coding, decide:

| Question | Drives |
|----------|--------|
| Simple utility vs rich UI? | CustomTkinter (default) vs PySide6 |
| Heavy custom widgets / docking? | PySide6 |
| Web-like UI / rapid prototype? | Flet |
| Already in project? | Match existing stack |

Default: **CustomTkinter** for small–medium apps. Switch to **PySide6** when the user needs complex layouts, model/view tables, or native OS integration. See [reference.md](reference.md) for full comparison.

**Step 2 — Project layout**

Prefer a flat, importable package:

```
myapp/
├── pyproject.toml
├── README.md
├── src/
│   └── myapp/
│       ├── __init__.py
│       ├── __main__.py      # python -m myapp
│       ├── app.py           # Application / CTk root setup
│       ├── ui/              # frames, dialogs, widgets
│       ├── services/        # file IO, API, processing
│       ├── models/          # dataclasses, state
│       └── config.py        # paths, constants
└── tests/
```

Rules:
- **UI never calls blocking I/O directly** — delegate to `services/` via threads or async workers.
- **One window class per major screen**; compose with frames, not mega-files.
- Use `pathlib.Path` and `platformdirs` for config/data dirs — never hardcode `~/` or `C:\`.

**Step 3 — Minimal app shell (CustomTkinter default)**

```python
# src/myapp/__main__.py
from myapp.app import run

if __name__ == "__main__":
    run()
```

```python
# src/myapp/app.py
import customtkinter as ctk
from myapp.ui.main_window import MainWindow

def run() -> None:
    ctk.set_appearance_mode("system")
    ctk.set_default_color_theme("blue")
    app = MainWindow()
    app.mainloop()
```

```python
# src/myapp/ui/main_window.py
import customtkinter as ctk

class MainWindow(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        self.title("My App")
        self.geometry("900x600")
        self.minsize(640, 480)
        self._build_ui()

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)
        # ... widgets
```

**Step 4 — Long-running work (critical)**

Never block the GUI thread. Pattern:

```python
import threading
import queue

class MainWindow(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        self._result_queue: queue.Queue = queue.Queue()
        self.after(100, self._poll_results)

    def _start_job(self) -> None:
        self._set_busy(True)
        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self) -> None:
        try:
            result = do_heavy_work()
            self._result_queue.put(("ok", result))
        except Exception as exc:
            self._result_queue.put(("err", exc))

    def _poll_results(self) -> None:
        try:
            while True:
                status, payload = self._result_queue.get_nowait()
                self._set_busy(False)
                if status == "ok":
                    self._on_success(payload)
                else:
                    self._on_error(payload)
        except queue.Empty:
            pass
        self.after(100, self._poll_results)
```

For PySide6, use `QThread` + signals instead of raw threads + queue. See [reference.md](reference.md).

**Step 5 — Settings and paths**

```python
# src/myapp/config.py
from pathlib import Path
from platformdirs import user_config_dir

APP_NAME = "myapp"
CONFIG_DIR = Path(user_config_dir(APP_NAME, appauthor=False))
CONFIG_DIR.mkdir(parents=True, exist_ok=True)
SETTINGS_PATH = CONFIG_DIR / "settings.json"
```

Persist with `json` or `tomllib`/`tomli-w`. Load on startup; save on change or exit. Never store secrets in plain JSON — use OS keyring (`keyring` package) when needed.

**Step 6 — Error UX**

- Catch errors in workers; surface user-friendly messages in the UI (not stack traces).
- Log full tracebacks to a file under config dir or `%LOCALAPPDATA%`.
- Disable destructive actions while busy; re-enable in `_poll_results` / signal handlers.
- Confirm before overwrite/delete; use native file dialogs (`tkinter.filedialog` or Qt equivalents).

**Step 7 — Dependencies (`pyproject.toml`)**

```toml
[project]
name = "myapp"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "customtkinter>=5.2",
    "platformdirs>=4.0",
]

[project.scripts]
myapp = "myapp.app:run"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/myapp"]
```

Install editable: `pip install -e ".[dev]"`. Run: `python -m myapp` or `myapp`.

## UI conventions

- **Layout**: grid with `weight=1` on expandable rows/columns; avoid absolute pixel sizing for main content.
- **Responsive**: bind `<Configure>` (tk) or use Qt layouts; test at min window size.
- **Theming**: respect system light/dark when the framework supports it.
- **Accessibility**: set widget labels; keyboard shortcuts for primary actions (Ctrl+O, Ctrl+S).
- **Icons**: bundle under `src/myapp/assets/`; resolve with `importlib.resources` or `Path(__file__).parent`.

## Packaging checklist

Only when the user wants a distributable binary:

- [ ] Pin dependencies in `requirements.txt` or lockfile
- [ ] Test `pyinstaller` (or `briefcase`) on target OS
- [ ] Bundle assets via `--add-data` (PyInstaller) or spec file
- [ ] Smoke-test the built exe/app on a clean machine
- [ ] Code-sign on macOS/Windows if shipping publicly

Details: [reference.md](reference.md#packaging).

## Anti-patterns

| Avoid | Do instead |
|-------|------------|
| Blocking `time.sleep` / network / disk on main thread | Worker thread + queue or QThread |
| Giant single-file UI | Split `ui/`, `services/`, `models/` |
| Hardcoded paths | `platformdirs` + `pathlib` |
| Silent failures in workers | Queue errors back to UI + log file |
| Shipping without testing packaged build | Build and run on target OS first |

## When user already has a codebase

1. Read existing framework and match its patterns.
2. Do not migrate frameworks unless asked.
3. Extend with the same threading and path conventions above.

## Additional resources

- Framework comparison, PySide6 threading, PyInstaller: [reference.md](reference.md)
- Starter patterns and file-picker example: [examples.md](examples.md)
