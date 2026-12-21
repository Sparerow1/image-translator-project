"""Review tool for the hand-checked test set (D10).

A small PySide6 window to check and correct test-page masks:

- the page is shown with the mask on top (red = text, yellow = ignore);
  boxes still flagged for checking have an orange frame;
- left-drag paints text, right-drag erases; ``E`` (or the Eraser button)
  makes left-drag erase too, for touchpads that can't right-drag;
  ``[``/``]`` change brush size;
- mouse wheel zooms, middle-drag pans, ``M`` hides/shows the mask;
- ``A`` approves the page (saves it) and jumps to the next page that is not
  approved yet; ``U`` jumps there without approving; ``N``/``P`` step to the
  next/previous page in order, approved or not;
  ``Ctrl+Z`` undoes the last stroke; ``Ctrl+S`` saves.

Run with ``python -m training.detection review <testset folder>``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QAction, QColor, QImage, QKeySequence, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
    QLabel,
    QMainWindow,
    QToolBar,
)

from ..dataset.automask import BACKGROUND, IGNORE, TEXT
from ..dataset.export import read_gray, write_image
from .core import ReviewStatus, TestSet

logger = logging.getLogger(__name__)

MIN_BRUSH, MAX_BRUSH = 1, 60
_UNDO_LIMIT = 30


def gray_to_qimage(gray: np.ndarray) -> QImage:
    """Copy a ``uint8`` grayscale array into a ``QImage``."""
    gray = np.ascontiguousarray(gray)
    height, width = gray.shape
    return QImage(gray.data, width, height, width, QImage.Format.Format_Grayscale8).copy()


def mask_to_overlay(mask: np.ndarray, alpha: int = 110) -> QImage:
    """Colour the mask for display: text red, ignore yellow, background clear."""
    height, width = mask.shape
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    rgba[mask == TEXT] = (255, 0, 0, alpha)
    rgba[mask == IGNORE] = (255, 200, 0, alpha)
    return QImage(rgba.data, width, height, 4 * width, QImage.Format.Format_RGBA8888).copy()


class MaskCanvas(QGraphicsView):
    """Page + editable mask overlay with brush painting, zoom and pan."""

    def __init__(self, parent=None) -> None:  # noqa: ANN001 - Qt parent
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self._page_item = QGraphicsPixmapItem()
        self._mask_item = QGraphicsPixmapItem()
        self.scene().addItem(self._page_item)
        self.scene().addItem(self._mask_item)
        self._frames: list[QGraphicsRectItem] = []
        self.mask: np.ndarray | None = None
        self.brush = 4
        self.erase_mode = False
        """When on, left-drag erases instead of painting (right-drag always erases)."""
        self.dirty = False
        self._undo: list[np.ndarray] = []
        self._painting: int | None = None
        self._last: QPointF | None = None
        self._pan_from: QPointF | None = None

    def load(self, gray: np.ndarray, mask: np.ndarray, flagged: list[list[int]]) -> None:
        """Show a page, its mask and orange frames around ``flagged`` boxes."""
        self.mask = mask.copy()
        self._undo.clear()
        self.dirty = False
        self._page_item.setPixmap(QPixmap.fromImage(gray_to_qimage(gray)))
        for frame in self._frames:
            self.scene().removeItem(frame)
        self._frames = []
        pen = QPen(QColor(255, 140, 0), 3)
        for x0, y0, x1, y1 in flagged:
            frame = self.scene().addRect(x0, y0, x1 - x0, y1 - y0, pen)
            self._frames.append(frame)
        self.scene().setSceneRect(0, 0, gray.shape[1], gray.shape[0])
        self._refresh()
        self.resetTransform()
        self.fitInView(self.scene().sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def toggle_mask(self) -> None:
        self._mask_item.setVisible(not self._mask_item.isVisible())

    def undo(self) -> None:
        if self._undo:
            self.mask = self._undo.pop()
            self.dirty = True
            self._refresh()

    def paint_line(self, start: QPointF, end: QPointF, value: int) -> None:
        """Paint (``TEXT``) or erase (``BACKGROUND``) a brush stroke in scene coordinates."""
        if self.mask is None:
            return
        cv2.line(self.mask, (round(start.x()), round(start.y())),
                 (round(end.x()), round(end.y())), int(value),
                 thickness=max(1, self.brush * 2 - 1))
        self.dirty = True
        self._refresh()

    def _refresh(self) -> None:
        if self.mask is not None:
            self._mask_item.setPixmap(QPixmap.fromImage(mask_to_overlay(self.mask)))

    # Mouse/wheel handling ---------------------------------------------
    def wheelEvent(self, event) -> None:  # noqa: ANN001, N802 - Qt override
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self.scale(factor, factor)

    def mousePressEvent(self, event) -> None:  # noqa: ANN001, N802 - Qt override
        if event.button() == Qt.MouseButton.MiddleButton:
            self._pan_from = event.position()
            return
        if event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton) \
                and self.mask is not None:
            self._undo.append(self.mask.copy())
            del self._undo[:-_UNDO_LIMIT]
            paints = event.button() == Qt.MouseButton.LeftButton and not self.erase_mode
            self._painting = TEXT if paints else BACKGROUND
            self._last = self.mapToScene(event.position().toPoint())
            self.paint_line(self._last, self._last, self._painting)
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: ANN001, N802 - Qt override
        if self._pan_from is not None:
            delta = event.position() - self._pan_from
            self._pan_from = event.position()
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - round(delta.x()))
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - round(delta.y()))
            return
        if self._painting is not None and self._last is not None:
            point = self.mapToScene(event.position().toPoint())
            self.paint_line(self._last, point, self._painting)
            self._last = point
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: ANN001, N802 - Qt override
        self._painting = None
        self._last = None
        self._pan_from = None
        super().mouseReleaseEvent(event)


class ReviewWindow(QMainWindow):
    """Steps through the test pages; saves masks and review state."""

    def __init__(self, test_set: TestSet, start_at_first_unapproved: bool = True) -> None:
        super().__init__()
        self.test_set = test_set
        self.ids = [record.id for record in test_set.records]
        self.canvas = MaskCanvas(self)
        self.setCentralWidget(self.canvas)
        self.status_label = QLabel()
        self.statusBar().addWidget(self.status_label)
        toolbar = QToolBar("Review", self)
        self.addToolBar(toolbar)
        self.eraser_action = QAction("Eraser (E)", self)
        self.eraser_action.setCheckable(True)
        self.eraser_action.setShortcut(QKeySequence("E"))
        self.eraser_action.toggled.connect(self.set_erase_mode)
        toolbar.addAction(self.eraser_action)
        for text, keys, slot in (
            ("Previous (P)", "P", lambda: self.go(self.index - 1)),
            ("Next (N)", "N", lambda: self.go(self.index + 1)),
            ("Next to check (U)", "U", self.go_to_next_pending),
            ("Approve (A)", "A", self.approve),
            ("Mask on/off (M)", "M", self.canvas.toggle_mask),
            ("Brush - ([)", "[", lambda: self.set_brush(self.canvas.brush - 1)),
            ("Brush + (])", "]", lambda: self.set_brush(self.canvas.brush + 1)),
            ("Undo", QKeySequence.StandardKey.Undo, self.canvas.undo),
            ("Save", QKeySequence.StandardKey.Save, self.save),
        ):
            action = QAction(text, self)
            action.setShortcut(QKeySequence(keys))
            action.triggered.connect(slot)
            toolbar.addAction(action)
        self.index = 0
        if start_at_first_unapproved:
            pending = [i for i, pid in enumerate(self.ids)
                       if test_set.reviews[pid].status is not ReviewStatus.APPROVED]
            self.index = pending[0] if pending else 0
        self.resize(1000, 1100)
        if self.ids:
            self.go(self.index)

    @property
    def page_id(self) -> str:
        return self.ids[self.index]

    def go(self, index: int) -> None:
        """Save the current page if edited, then show page ``index``."""
        if not self.ids or not 0 <= index < len(self.ids):
            return
        if self.canvas.mask is not None and self.canvas.dirty:
            self.save()
        self.index = index
        record = self.test_set.record(self.page_id)
        review = self.test_set.reviews[self.page_id]
        gray = read_gray(self.test_set.image_path(self.page_id))
        mask = read_gray(self.test_set.mask_path(self.page_id))
        self.canvas.load(gray, mask, [record.boxes[i] for i in review.flagged])
        self._update_status()

    def save(self) -> None:
        """Write the current mask (if edited) and ``review.json``."""
        if self.canvas.mask is not None and self.canvas.dirty:
            write_image(self.test_set.mask_path(self.page_id), self.canvas.mask)
            self.canvas.dirty = False
        self.test_set.save()
        self._update_status()

    def next_pending(self) -> int | None:
        """Index of the next page after the current one that is not approved.

        Searches forward and wraps around to the start; ``None`` if every
        other page is approved.
        """
        count = len(self.ids)
        for step in range(1, count):
            index = (self.index + step) % count
            if self.test_set.reviews[self.ids[index]].status is not ReviewStatus.APPROVED:
                return index
        return None

    def go_to_next_pending(self) -> None:
        """Show the next page that still needs checking (stays put if none)."""
        index = self.next_pending()
        if index is not None:
            self.go(index)

    def approve(self) -> None:
        """Approve the page (clears its flags), save it, and show the next page to check.

        When every page is approved, the window stays on this page.
        """
        review = self.test_set.reviews[self.page_id]
        review.status = ReviewStatus.APPROVED
        review.flagged = []
        self.canvas.dirty = True  # always write the approved mask
        self.save()
        index = self.next_pending()
        # Reload this page when nothing is left, so its old frames disappear.
        self.go(self.index if index is None else index)

    def set_erase_mode(self, on: bool) -> None:
        """Make left-drag erase (``on``) or paint; kept when changing pages."""
        self.canvas.erase_mode = on
        if self.eraser_action.isChecked() != on:
            self.eraser_action.setChecked(on)
        self._update_status()

    def set_brush(self, size: int) -> None:
        self.canvas.brush = min(MAX_BRUSH, max(MIN_BRUSH, size))
        self._update_status()

    def closeEvent(self, event) -> None:  # noqa: ANN001, N802 - Qt override
        self.save()
        super().closeEvent(event)

    def _update_status(self) -> None:
        if not self.ids:
            return
        review = self.test_set.reviews[self.page_id]
        counts = self.test_set.counts()
        self.status_label.setText(
            f"{self.index + 1}/{len(self.ids)}  {self.page_id}  [{review.status.value}]"
            f"  flagged boxes: {len(review.flagged)}  brush: {self.canvas.brush}px"
            f"  {'ERASING' if self.canvas.erase_mode else 'painting'}"
            f"  |  approved {counts['approved']}, checked {counts['checked']},"
            f" draft {counts['draft']}")
        self.setWindowTitle(f"Test-set review — {self.page_id}")


def run(root: Path) -> int:
    """Open the review window for the test set in ``root``."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    window = ReviewWindow(TestSet.load(root))
    window.show()
    return app.exec()
