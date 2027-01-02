"""ReviewPanel: per-region edit UI for the optional review step.

Binds to the currently selected region (single source of truth in the canvas).
Edits are staged locally and committed on **Apply**, so a misclick does not
lose work (``pyside6-ui`` ReviewPanel). Surfaces low-confidence / flagged
regions for attention.
"""

from __future__ import annotations

import logging

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..models.enums import RegionKind
from ..models.regions import TranslatedRegion
from .fonts import font_for

logger = logging.getLogger(__name__)


def _reason_text(reason: str) -> str:
    """A review reason (``"low_confidence: why"``) as shown to the user."""
    kind, _, detail = reason.partition(": ")
    kind = kind.replace("_", " ").capitalize()
    return f"{kind}: {detail}" if detail else kind


class ReviewPanel(QWidget):
    """Edit OCR text, translation, and the SFX flag for one region."""

    applied = Signal(int, str, str)   # region_id, ocr_text, translation_text
    sfx_toggled = Signal(int, bool)   # region_id, is_sfx
    region_picked = Signal(int)       # region_id selected in the list

    def __init__(self) -> None:
        super().__init__()
        self._regions: dict[int, TranslatedRegion] = {}
        self._current_id: int | None = None

        layout = QVBoxLayout(self)
        self._list = QListWidget()
        self._list.currentItemChanged.connect(self._on_list_changed)
        layout.addWidget(QLabel("Regions"))
        layout.addWidget(self._list)

        self._status = QLabel("")
        self._status.setTextFormat(Qt.TextFormat.PlainText)  # Reasons can quote a model.
        self._status.setWordWrap(True)
        layout.addWidget(self._status)

        layout.addWidget(QLabel("Source (OCR)"))
        self._ocr_edit = QPlainTextEdit()
        self._ocr_edit.setFont(font_for("ja", self.font()))
        layout.addWidget(self._ocr_edit)

        layout.addWidget(QLabel("Translation"))
        self._translation_edit = QPlainTextEdit()
        layout.addWidget(self._translation_edit)

        self._sfx_box = QCheckBox("Treat as SFX (skip dialogue translation)")
        self._sfx_box.toggled.connect(self._on_sfx_toggled)
        layout.addWidget(self._sfx_box)

        self._apply_btn = QPushButton("Apply")
        self._apply_btn.clicked.connect(self._on_apply)
        layout.addWidget(self._apply_btn)
        self.setMinimumWidth(260)
        self._set_enabled(False)

    def set_regions(self, regions: list[TranslatedRegion]) -> None:
        """Populate the panel from a page's translated regions."""
        self._regions = {r.region_id: r for r in regions}
        with QSignalBlocker(self._list):  # Clearing selects each remaining row in turn.
            self._list.clear()
        self._on_list_changed(None, None)
        for region in regions:
            item = QListWidgetItem(self._label(region))
            item.setData(0x0100, region.region_id)  # Qt.UserRole
            self._list.addItem(item)
        if regions:
            self._list.setCurrentRow(0)

    @staticmethod
    def _label(region: TranslatedRegion) -> str:
        flag = "⚠ " if region.needs_review else ""
        return f"{flag}#{region.region_id}: {region.translation.text[:24]}"

    def update_region(self, region: TranslatedRegion) -> None:
        """Show the new state of a region already in the list."""
        self._regions[region.region_id] = region
        for row in range(self._list.count()):
            item = self._list.item(row)
            if item.data(0x0100) == region.region_id:
                item.setText(self._label(region))
        if region.region_id == self._current_id:
            self._show_status(region)

    def select(self, region_id: int) -> None:
        """Select a region by id (e.g. from the canvas)."""
        for row in range(self._list.count()):
            if self._list.item(row).data(0x0100) == region_id:
                self._list.setCurrentRow(row)
                return

    def current_region_id(self) -> int | None:
        return self._current_id

    # --- internal ---------------------------------------------------------
    def _set_enabled(self, enabled: bool) -> None:
        for widget in (self._ocr_edit, self._translation_edit, self._sfx_box,
                       self._apply_btn):
            widget.setEnabled(enabled)

    def _on_list_changed(self, current: QListWidgetItem | None, _prev) -> None:
        if current is None:
            self._current_id = None
            self._set_enabled(False)
            for widget in (self._ocr_edit, self._translation_edit, self._status):
                widget.clear()
            return
        region_id = current.data(0x0100)
        self._current_id = region_id
        region = self._regions[region_id]
        self._ocr_edit.setPlainText(region.ocr.text)
        self._translation_edit.setFont(font_for(region.target_lang, self.font()))
        self._translation_edit.setPlainText(region.translation.text)
        with QSignalBlocker(self._sfx_box):  # Only a click is the user's choice.
            self._sfx_box.setChecked(region.region.kind is RegionKind.SFX)
        self._show_status(region)
        self._set_enabled(True)
        self.region_picked.emit(region_id)

    def _show_status(self, region: TranslatedRegion) -> None:
        conf = region.translation.confidence
        flag = ""
        if region.needs_review:
            flag = "\n".join([" — flagged for review", *map(_reason_text, region.review_reasons)])
        self._status.setText(f"Confidence: {conf:.2f}{flag}")

    def _on_apply(self) -> None:
        if self._current_id is None:
            return
        self.applied.emit(self._current_id, self._ocr_edit.toPlainText(),
                          self._translation_edit.toPlainText())

    def _on_sfx_toggled(self, checked: bool) -> None:
        if self._current_id is not None:
            self.sfx_toggled.emit(self._current_id, checked)
