"""JobQueue: list of imported pages for the current job (1–10 images)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import QListWidget, QListWidgetItem


class JobQueue(QListWidget):
    """Shows the imported page files; selecting one previews it on the canvas."""

    page_activated = Signal(int)  # position in the list

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumWidth(180)
        self.currentRowChanged.connect(self._on_row_changed)

    def set_pages(self, paths: list[Path]) -> None:
        """Replace the queue contents with ``paths``."""
        with QSignalBlocker(self):  # Clearing selects each remaining row in turn.
            self.clear()
        for path in paths:
            item = QListWidgetItem(path.name)
            item.setData(0x0100, str(path))  # Qt.UserRole
            self.addItem(item)
        if paths:
            self.setCurrentRow(0)

    def paths(self) -> list[Path]:
        return [Path(self.item(i).data(0x0100)) for i in range(self.count())]

    def set_flagged(self, counts: list[int]) -> None:
        """Mark the pages with text to check; ``counts`` holds how many each page has."""
        for row, (path, count) in enumerate(zip(self.paths(), counts, strict=False)):
            self.item(row).setText(f"⚠ {path.name} ({count} to check)" if count else path.name)

    def _on_row_changed(self, row: int) -> None:
        if row >= 0:
            self.page_activated.emit(row)
