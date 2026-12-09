# Python Desktop App — Examples

## Example 1: File converter utility

**User request**: "Desktop app to pick a folder and convert PNGs to WebP."

**Structure**:

```
png2webp/
├── pyproject.toml
└── src/png2webp/
    ├── __main__.py
    ├── app.py
    ├── config.py
    ├── ui/main_window.py
    └── services/converter.py
```

**Key behaviors**:
- Folder picker → list PNG count → Convert button
- Progress bar updated from worker via queue
- Output folder defaults to `<input>/webp/`
- Settings remember last input folder

## Example 2: Settings persistence

```python
import json
from dataclasses import dataclass, asdict
from myapp.config import SETTINGS_PATH

@dataclass
class Settings:
    last_dir: str = ""
    theme: str = "system"

    @classmethod
    def load(cls) -> "Settings":
        if SETTINGS_PATH.exists():
            return cls(**json.loads(SETTINGS_PATH.read_text(encoding="utf-8")))
        return cls()

    def save(self) -> None:
        SETTINGS_PATH.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
```

Wire `Settings.load()` in window `__init__`; call `save()` after folder pick or on `WM_DELETE_WINDOW`.

## Example 3: Open/save dialogs (CustomTkinter)

```python
from tkinter import filedialog

def pick_folder(initial: str = "") -> str | None:
    return filedialog.askdirectory(initialdir=initial or None) or None

def pick_files() -> list[str]:
    paths = filedialog.askopenfilenames(filetypes=[("Images", "*.png *.jpg")])
    return list(paths)
```

Update `Settings.last_dir` from the chosen path's parent.

## Example 4: Busy state

```python
def _set_busy(self, busy: bool) -> None:
    state = "disabled" if busy else "normal"
    self.convert_btn.configure(state=state)
    if busy:
        self.status_label.configure(text="Converting…")
        self.progress.start()
    else:
        self.progress.stop()
```

## Example 5: Graceful shutdown

```python
def __init__(self) -> None:
    super().__init__()
    self.protocol("WM_DELETE_WINDOW", self._on_close)

def _on_close(self) -> None:
    if self._worker_running:
        # optional: ask to cancel
        return
    self.settings.save()
    self.destroy()
```

PySide6 equivalent: override `closeEvent` and call `settings.save()` before `accept()`.
