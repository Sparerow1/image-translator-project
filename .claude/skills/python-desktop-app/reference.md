# Python Desktop App — Reference

## Framework selection

| Framework | Best for | Trade-offs |
|-----------|----------|------------|
| **CustomTkinter** (default) | Utilities, tools, simple dashboards | Limited native widgets; fine for most agent-built apps |
| **PySide6** | Complex UIs, tables, docking, professional apps | Larger dependency; Qt licensing awareness for closed source |
| **tkinter** (stdlib) | Zero-deps minimal tools | Dated look unless styled |
| **Flet** | Web-skilled teams, rapid MVPs | Heavier runtime; different mental model |
| **Dear PyGui** | Real-time plots, internal tools | Niche; less conventional app chrome |

**Decision rule**: start CustomTkinter unless the user names a framework or needs Qt-specific features (system tray, native file associations, complex model/view).

### PySide6 shell

```python
import sys
from PySide6.QtWidgets import QApplication, QMainWindow

def run() -> None:
    app = QApplication(sys.argv)
    window = QMainWindow()
    window.setWindowTitle("My App")
    window.resize(900, 600)
    window.show()
    sys.exit(app.exec())
```

### PySide6 background work

```python
from PySide6.QtCore import QThread, Signal, QObject

class Worker(QObject):
    finished = Signal(object)
    failed = Signal(str)

    def run(self) -> None:
        try:
            self.finished.emit(do_work())
        except Exception as exc:
            self.failed.emit(str(exc))

# In window: create QThread, move Worker, connect signals, start thread.
# Never touch widgets from Worker.run — emit signals only.
```

## Asset paths

```python
from importlib.resources import files

def asset_path(name: str) -> str:
    return str(files("myapp.assets").joinpath(name))
```

For PyInstaller one-file builds, use `sys._MEIPASS` when frozen:

```python
import sys
from pathlib import Path

def resource_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent.parent / "assets"
```

## Logging

```python
import logging
from myapp.config import CONFIG_DIR

LOG_PATH = CONFIG_DIR / "app.log"

def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(LOG_PATH, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
```

## Packaging

### PyInstaller (most common)

```bash
pip install pyinstaller
pyinstaller --name MyApp --windowed --onedir \
  --add-data "src/myapp/assets:myapp/assets" \
  -m myapp
```

- `--windowed` / `-w`: no console on Windows/macOS.
- Prefer `--onedir` for faster startup; `--onefile` for single exe (slower cold start).
- Custom spec file when hooks fail (hidden imports, data files).

Common hidden imports: `PIL._tkinter_finder`, Qt plugins, `customtkinter`.

### macOS notes

- `.app` bundle from PyInstaller; test Gatekeeper locally.
- Retina: use `@2x` assets or vector icons where possible.

### Windows notes

- Use `pathlib`; avoid `\` in string literals.
- `%LOCALAPPDATA%` via `platformdirs`, not manual env vars.

### Linux notes

- AppImage or distro package; ensure GTK/Qt libs match target.
- Test on target distro, not only dev WSL (GUI may differ).

## Testing

- Unit-test `services/` and `models/` without GUI.
- Optional: `pytest-qt` for PySide6 widget tests.
- Manual smoke: launch, resize window, run one background job, quit cleanly.

## Security

- Validate all file paths from dialogs before read/write.
- Sanitize user strings shown in labels (no HTML injection in rich widgets).
- Do not embed API keys; use env vars or OS keyring.
