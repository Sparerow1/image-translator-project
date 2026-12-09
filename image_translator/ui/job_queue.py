"""JobQueue: list of imported pages for the current job (1–10 images)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QListWidget, QListWidgetItem


class JobQueue(QListWidget):
    """Shows the imported page files; selecting one previews it on the canvas."""

    page_activated = Signal(object)  # Path

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumWidth(180)
        self.currentItemChanged.connect(self._on_current_changed)

    def set_pages(self, paths: list[Path]) -> None:
        """Replace the queue contents with ``paths``."""
        self.clear()
        for path in paths:
            item = QListWidgetItem(path.name)
            item.setData(0x0100, str(path))  # Qt.UserRole
            self.addItem(item)
        if paths:
            self.setCurrentRow(0)

    def paths(self) -> list[Path]:
        return [Path(self.item(i).data(0x0100)) for i in range(self.count())]

    def _on_current_changed(self, current: QListWidgetItem | None, _prev) -> None:
        if current is not None:
            self.page_activated.emit(Path(current.data(0x0100)))
