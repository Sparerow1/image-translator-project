"""Series glossary review UI (roadmap step 7, ``PLAN.md`` "Glossary review UI").

- :class:`GlossaryDialog` — pick a series and target language; approve,
  reject or edit pending entries, and add, edit or delete approved ones.
- :class:`GlossaryEntryDialog` — small form to edit one entry.
- :class:`GlossaryBanner` — the "N new glossary entries" strip the main
  window shows after a job, with quick *Approve all* / *Review…* actions.

Workspace access goes through an injected ``open_workspace`` callable, so the
widgets stay free of service wiring and tests can pass a temp workspace.
Glossary reads/writes are local (ChromaDB on disk) and run on the GUI thread;
the workspace serializes them with the pipeline thread. Opening a series for
the first time can take a few seconds (it loads the embedding model).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import replace

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..models.enums import TargetLang
from ..models.translation import EntryType, GlossaryEntry
from ..rag.workspace import WORKSPACE_ERRORS, SeriesWorkspace

logger = logging.getLogger(__name__)

WorkspaceOpener = Callable[[str], SeriesWorkspace]



class GlossaryEntryDialog(QDialog):
    """Edit the source, translation and type of one glossary entry."""

    def __init__(self, entry: GlossaryEntry, *, title: str = "Edit glossary entry",
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self._entry = entry
        form = QFormLayout(self)
        self.source_edit = QLineEdit(entry.source_text)
        form.addRow("Japanese", self.source_edit)
        self.target_edit = QLineEdit(entry.target_text)
        form.addRow("Translation", self.target_edit)
        self.type_combo = QComboBox()
        self.type_combo.addItems([t.value for t in EntryType])
        self.type_combo.setCurrentText(entry.entry_type.value)
        form.addRow("Type", self.type_combo)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._accept_if_valid)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def entry(self) -> GlossaryEntry:
        """The edited entry (same ``canonical_id``, confidence set to 1.0)."""
        return replace(self._entry, source_text=self.source_edit.text().strip(),
                       target_text=self.target_edit.text().strip(),
                       entry_type=EntryType(self.type_combo.currentText()),
                       confidence=1.0)

    def _accept_if_valid(self) -> None:
        if self.source_edit.text().strip() and self.target_edit.text().strip():
            self.accept()
        else:
            QMessageBox.warning(self, "Missing text",
                                "Enter both the Japanese text and its translation.")


class GlossaryDialog(QDialog):
    """Manage one series' glossary: pending queue and approved entries.

    Args:
        open_workspace: Returns the workspace for a series slug.
        series: Series to offer in the picker (``current_series`` is added if
            missing).
        current_series: Series selected on open.
        target_lang: Target language selected on open.

    Signals:
        changed: Emitted after any write (approve, reject, edit, add, delete).
    """

    changed = Signal()

    _PENDING_COLUMNS = ("Japanese", "Translation", "Type", "Confidence", "Found",
                        "Current entry")
    _ENTRY_COLUMNS = ("Japanese", "Translation", "Type")

    def __init__(self, *, open_workspace: WorkspaceOpener, series: Sequence[str],
                 current_series: str, target_lang: TargetLang,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Series Glossary")
        self.setMinimumSize(720, 420)
        self._open_workspace = open_workspace
        self._pending: list[GlossaryEntry] = []
        self._entries: list[GlossaryEntry] = []

        layout = QVBoxLayout(self)
        layout.addLayout(self._build_pickers(series, current_series, target_lang))
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_pending_tab(), "Pending")
        self.tabs.addTab(self._build_entries_tab(), "Glossary")
        layout.addWidget(self.tabs, 1)
        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(self.reject)
        layout.addWidget(close)

        self.series_combo.currentTextChanged.connect(lambda _: self.refresh())
        self.lang_combo.currentTextChanged.connect(lambda _: self.refresh())
        self.refresh()

    # --- construction -----------------------------------------------------
    def _build_pickers(self, series: Sequence[str], current_series: str,
                       target_lang: TargetLang) -> QHBoxLayout:
        row = QHBoxLayout()
        self.series_combo = QComboBox()
        names = list(series)
        if current_series and current_series not in names:
            names.append(current_series)
        self.series_combo.addItems(sorted(names))
        self.series_combo.setCurrentText(current_series)
        row.addWidget(QLabel("Series"))
        row.addWidget(self.series_combo, 1)
        self.lang_combo = QComboBox()
        self.lang_combo.addItems([TargetLang.EN.value, TargetLang.ZH.value])
        self.lang_combo.setCurrentText(target_lang.value)
        row.addWidget(QLabel("Target"))
        row.addWidget(self.lang_combo)
        return row

    def _build_pending_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.addWidget(QLabel(
            "Names and terms the translator suggested with medium confidence, "
            "or that clash with an existing entry (⚠). Approved entries are "
            "used on every later page of this series."))
        self.pending_table = self._table(self._PENDING_COLUMNS)
        layout.addWidget(self.pending_table, 1)
        row = QHBoxLayout()
        self.approve_btn = QPushButton("Approve")
        self.approve_btn.clicked.connect(lambda: self.approve_selected())
        self.edit_approve_btn = QPushButton("Edit && approve…")
        self.edit_approve_btn.clicked.connect(self._on_edit_approve)
        self.reject_btn = QPushButton("Reject")
        self.reject_btn.clicked.connect(self.reject_selected)
        self.approve_all_btn = QPushButton("Approve all new")
        self.approve_all_btn.setToolTip(
            "Approve every pending entry that does not clash with an existing "
            "one. Clashes (⚠) stay here for you to decide.")
        self.approve_all_btn.clicked.connect(self.approve_all_new)
        for button in (self.approve_btn, self.edit_approve_btn, self.reject_btn):
            row.addWidget(button)
        row.addStretch(1)
        row.addWidget(self.approve_all_btn)
        layout.addLayout(row)
        return tab

    def _build_entries_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.entries_table = self._table(self._ENTRY_COLUMNS)
        layout.addWidget(self.entries_table, 1)
        row = QHBoxLayout()
        self.add_btn = QPushButton("Add…")
        self.add_btn.clicked.connect(self._on_add)
        self.edit_btn = QPushButton("Edit…")
        self.edit_btn.clicked.connect(self._on_edit_entry)
        self.delete_btn = QPushButton("Delete")
        self.delete_btn.clicked.connect(self._on_delete)
        for button in (self.add_btn, self.edit_btn, self.delete_btn):
            row.addWidget(button)
        row.addStretch(1)
        layout.addLayout(row)
        return tab

    @staticmethod
    def _table(columns: Sequence[str]) -> QTableWidget:
        table = QTableWidget(0, len(columns))
        table.setHorizontalHeaderLabels(list(columns))
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents)
        table.horizontalHeader().setStretchLastSection(True)
        table.verticalHeader().setVisible(False)
        return table

    # --- state ------------------------------------------------------------
    @property
    def series(self) -> str:
        """The selected series slug."""
        return self.series_combo.currentText()

    @property
    def target_lang(self) -> TargetLang:
        """The selected target language."""
        return TargetLang(self.lang_combo.currentText())

    def pending_entries(self) -> list[GlossaryEntry]:
        """Pending entries as shown, in table order."""
        return list(self._pending)

    def glossary_entries(self) -> list[GlossaryEntry]:
        """Approved entries as shown, in table order."""
        return list(self._entries)

    def refresh(self) -> None:
        """Reload both tables from the selected series and language."""
        self._pending, self._entries = [], []
        conflicts: dict[str, GlossaryEntry | None] = {}
        try:
            workspace = self._workspace()
            if workspace is not None:
                self._pending = workspace.pending(self.target_lang)
                self._entries = workspace.entries(self.target_lang)
                conflicts = {e.canonical_id: workspace.conflicting_entry(e, self.target_lang)
                             for e in self._pending}
        except WORKSPACE_ERRORS as exc:
            self._show_error(exc)
        else:
            self.status_label.setText(
                f"{len(self._pending)} pending, {len(self._entries)} in the glossary.")
        self._fill_pending(conflicts)
        self._fill_entries()

    def _fill_pending(self, conflicts: dict[str, GlossaryEntry | None]) -> None:
        self.pending_table.setRowCount(len(self._pending))
        for row, entry in enumerate(self._pending):
            current = conflicts.get(entry.canonical_id)
            cells = (entry.source_text, entry.target_text, entry.entry_type.value,
                     f"{entry.confidence:.2f}", _page_label(entry.first_seen),
                     f"⚠ clashes with: {current.target_text}" if current else "")
            for col, text in enumerate(cells):
                self.pending_table.setItem(row, col, QTableWidgetItem(text))
        if self._pending:
            self.pending_table.selectRow(0)
        has_rows = bool(self._pending)
        for button in (self.approve_btn, self.edit_approve_btn, self.reject_btn,
                       self.approve_all_btn):
            button.setEnabled(has_rows)

    def _fill_entries(self) -> None:
        self.entries_table.setRowCount(len(self._entries))
        for row, entry in enumerate(self._entries):
            cells = (entry.source_text, entry.target_text, entry.entry_type.value)
            for col, text in enumerate(cells):
                self.entries_table.setItem(row, col, QTableWidgetItem(text))
        if self._entries:
            self.entries_table.selectRow(0)
        for button in (self.edit_btn, self.delete_btn):
            button.setEnabled(bool(self._entries))
        self.add_btn.setEnabled(bool(self.series))

    # --- pending actions --------------------------------------------------
    def approve_selected(self, edited: GlossaryEntry | None = None) -> None:
        """Approve the selected pending entry, or ``edited`` in its place."""
        entry = self._selected(self.pending_table, self._pending)
        if entry is None:
            return
        self._write(lambda ws: ws.approve(edited or entry, self.target_lang))

    def reject_selected(self) -> None:
        """Drop the selected pending entry."""
        entry = self._selected(self.pending_table, self._pending)
        if entry is not None:
            self._write(lambda ws: ws.reject(entry, self.target_lang))

    def approve_all_new(self) -> int:
        """Approve every pending entry that clashes with nothing.

        Returns:
            How many entries were approved.
        """
        count = 0

        def _approve(ws: SeriesWorkspace) -> None:
            nonlocal count
            for entry in list(self._pending):
                if ws.conflicting_entry(entry, self.target_lang) is None:
                    ws.approve(entry, self.target_lang)
                    count += 1

        self._write(_approve)
        return count

    def _on_edit_approve(self) -> None:
        entry = self._selected(self.pending_table, self._pending)
        if entry is None:
            return
        editor = GlossaryEntryDialog(entry, title="Edit and approve", parent=self)
        if editor.exec():
            self.approve_selected(editor.entry())

    # --- glossary actions -------------------------------------------------
    def _on_add(self) -> None:
        editor = GlossaryEntryDialog(GlossaryEntry(source_text="", target_text=""),
                                     title="Add glossary entry", parent=self)
        if editor.exec():
            new = editor.entry()
            if self._confirm_replacing(new):
                self._write(lambda ws: ws.approve(new, self.target_lang))

    def _on_edit_entry(self) -> None:
        entry = self._selected(self.entries_table, self._entries)
        if entry is None:
            return
        editor = GlossaryEntryDialog(entry, parent=self)
        if editor.exec():
            edited = editor.entry()
            if self._confirm_replacing(edited):
                self._write(lambda ws: ws.save_entry(edited, self.target_lang))

    def _confirm_replacing(self, entry: GlossaryEntry) -> bool:
        """Ask before ``entry`` replaces another entry with the same source.

        Returns True when nothing would be replaced or the user agreed.
        """
        try:
            workspace = self._workspace()
            others = [] if workspace is None else [
                e for e in workspace.entries_with_source(entry.source_text,
                                                         self.target_lang)
                if e.canonical_id != entry.canonical_id]
        except WORKSPACE_ERRORS as exc:
            self._show_error(exc)
            return False
        if not others:
            return True
        current = ", ".join(e.target_text for e in others)
        answer = QMessageBox.question(
            self, "Replace glossary entry",
            f"“{entry.source_text}” is already translated as “{current}”. "
            f"Replace it with “{entry.target_text}”?")
        return answer == QMessageBox.StandardButton.Yes

    def _on_delete(self) -> None:
        entry = self._selected(self.entries_table, self._entries)
        if entry is None:
            return
        answer = QMessageBox.question(
            self, "Delete glossary entry",
            f"Delete “{entry.source_text} → {entry.target_text}”? Later pages "
            "will no longer be told to use it.")
        if answer == QMessageBox.StandardButton.Yes:
            self._write(lambda ws: ws.delete_entry(entry.canonical_id, self.target_lang))

    # --- helpers ----------------------------------------------------------
    def _workspace(self) -> SeriesWorkspace | None:
        return self._open_workspace(self.series) if self.series else None

    def _write(self, action: Callable[[SeriesWorkspace], object]) -> None:
        try:
            workspace = self._workspace()
            if workspace is None:
                return
            action(workspace)
        except WORKSPACE_ERRORS as exc:
            self._show_error(exc)
            return
        self.refresh()
        self.changed.emit()

    @staticmethod
    def _selected(table: QTableWidget, rows: list[GlossaryEntry]) -> GlossaryEntry | None:
        row = table.currentRow()
        return rows[row] if 0 <= row < len(rows) else None

    def _show_error(self, exc: Exception) -> None:
        logger.warning("Glossary operation failed: %s", exc)
        self.status_label.setText(f"Glossary unavailable: {exc}")


class GlossaryBanner(QFrame):
    """Strip shown after a job when it left glossary entries to review.

    Signals:
        approve_all_requested: The user clicked *Approve all new*.
        review_requested: The user clicked *Review…*.
    """

    approve_all_requested = Signal()
    review_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 4, 8, 4)
        self.label = QLabel()
        self.label.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        row.addWidget(self.label, 1)
        self.approve_all_btn = QPushButton("Approve all new")
        self.approve_all_btn.setToolTip(
            "Approve this job's entries that do not clash with an existing one.")
        self.approve_all_btn.clicked.connect(self.approve_all_requested)
        row.addWidget(self.approve_all_btn)
        self.review_btn = QPushButton("Review…")
        self.review_btn.clicked.connect(self.review_requested)
        row.addWidget(self.review_btn)
        self.setVisible(False)

    def set_count(self, count: int) -> None:
        """Show the banner for ``count`` entries, or hide it when zero."""
        noun = "entry" if count == 1 else "entries"
        self.label.setText(f"📖 {count} new glossary {noun} from this job need review.")
        self.setVisible(count > 0)


def _page_label(first_seen: str) -> str:
    """``"job:ab12 page:3"`` → ``"page 4"`` (1-based); otherwise as stored."""
    for part in first_seen.split():
        if part.startswith("page:") and part[5:].isdigit():
            return f"page {int(part[5:]) + 1}"
    return first_seen
