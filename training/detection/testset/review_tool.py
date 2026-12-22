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
  ``Ctrl+Z`` undoes the last stroke; ``Ctrl+S`` saves;
- every box of the page has a thin yellow frame. ``B`` (Boxes) switches
  left-drag to drawing a new box; a click selects the smallest box under
  it (cyan; a press that moves less than ``CLICK_PX`` on screen is a
  click). For the selected box: ``1`` fills dark letters, ``2`` light
  letters, ``3`` both (letters with a contrasting outline, whole), ``4``
  letters by local threshold (all add to the paint and can be undone),
  ``X`` clears its paint, ``Del`` deletes the box (its paint stays). New
  boxes are saved at once.

Run with ``python -m training.detection review [--set testset|hardset]``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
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
from ..dataset.manga109 import Box
from .core import (
    MIN_BOX_PX,
    FillMethod,
    ReviewStatus,
    TestSet,
    add_box,
    box_at,
    clear_box,
    fill_box,
    remove_box,
)

logger = logging.getLogger(__name__)

MIN_BRUSH, MAX_BRUSH = 1, 60
_UNDO_LIMIT = 30
CLICK_PX = 6
"""In box mode, a press and release closer than this on screen is a click, not a box.

Measured in screen pixels, not page pixels: zoomed out, a few pixels of hand
wobble cover many page pixels and used to draw a tiny box instead of selecting."""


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
        """Orange frames of the flagged boxes."""
        self._box_items: list[QGraphicsRectItem] = []
        """Thin frames of every box (the selected one cyan)."""
        self._band: QGraphicsRectItem | None = None
        self._band_from: QPointF | None = None
        self._press_at: QPointF | None = None
        """Where the box-mode press happened, in view (screen) coordinates."""
        self._auto_fit = True
        """Re-fit the page when the view resizes, until the user zooms or pans."""
        self.box_mode = False
        """When on, left-drag draws a box and a click selects one."""
        self.on_box_drawn: Callable[[int, int, int, int], None] | None = None
        self.on_box_clicked: Callable[[float, float], None] | None = None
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
        self.show_flagged(flagged)
        self.scene().setSceneRect(0, 0, gray.shape[1], gray.shape[0])
        self._refresh()
        self.fit()

    def fit(self) -> None:
        """Zoom so the whole page fits the view (and keep it fitted on resize)."""
        self._auto_fit = True
        self.resetTransform()
        self.fitInView(self.scene().sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def show_flagged(self, flagged: list[list[int]]) -> None:
        """Replace the orange frames with frames around ``flagged`` boxes."""
        for frame in self._frames:
            self.scene().removeItem(frame)
        pen = QPen(QColor(255, 140, 0), 3)
        self._frames = [self.scene().addRect(x0, y0, x1 - x0, y1 - y0, pen)
                        for x0, y0, x1, y1 in flagged]

    def show_boxes(self, boxes: list[list[int]], selected: int | None = None) -> None:
        """Draw a thin frame around every box; the ``selected`` one in cyan."""
        for item in self._box_items:
            self.scene().removeItem(item)
        self._box_items = []
        for i, (x0, y0, x1, y1) in enumerate(boxes):
            pen = QPen(QColor(0, 200, 255) if i == selected else QColor(230, 200, 0),
                       3 if i == selected else 1)
            pen.setCosmetic(True)
            self._box_items.append(self.scene().addRect(x0, y0, x1 - x0, y1 - y0, pen))

    def set_mask(self, mask: np.ndarray) -> None:
        """Replace the mask (e.g. after a fill), keeping the old one for undo."""
        if self.mask is not None:
            self._undo.append(self.mask.copy())
            del self._undo[:-_UNDO_LIMIT]
        self.mask = mask
        self.dirty = True
        self._refresh()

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
    def resizeEvent(self, event) -> None:  # noqa: ANN001, N802 - Qt override
        super().resizeEvent(event)
        # A page loaded before the window had its final size (the first one,
        # or after the window manager resized it) would stay tiny.
        if self._auto_fit and self.mask is not None:
            self.fit()

    def wheelEvent(self, event) -> None:  # noqa: ANN001, N802 - Qt override
        self._auto_fit = False
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self.scale(factor, factor)

    def mousePressEvent(self, event) -> None:  # noqa: ANN001, N802 - Qt override
        if event.button() == Qt.MouseButton.MiddleButton:
            self._auto_fit = False
            self._pan_from = event.position()
            return
        if self.box_mode and event.button() == Qt.MouseButton.LeftButton:
            self._press_at = QPointF(event.position())   # copy: Qt reuses the event
            self._band_from = self.mapToScene(event.position().toPoint())
            pen = QPen(QColor(0, 200, 255), 2, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            self._band = self.scene().addRect(self._band_from.x(), self._band_from.y(), 0, 0, pen)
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
        if self._band is not None and self._band_from is not None:
            point = self.mapToScene(event.position().toPoint())
            start = self._band_from
            self._band.setRect(min(start.x(), point.x()), min(start.y(), point.y()),
                               abs(point.x() - start.x()), abs(point.y() - start.y()))
            return
        if self._painting is not None and self._last is not None:
            point = self.mapToScene(event.position().toPoint())
            self.paint_line(self._last, point, self._painting)
            self._last = point
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: ANN001, N802 - Qt override
        if self._band is not None and self._band_from is not None:
            start, end = self._band_from, self.mapToScene(event.position().toPoint())
            moved = event.position() - (self._press_at or event.position())
            self.scene().removeItem(self._band)
            self._band, self._band_from, self._press_at = None, None, None
            x0, x1 = sorted((round(start.x()), round(end.x())))
            y0, y1 = sorted((round(start.y()), round(end.y())))
            is_click = abs(moved.x()) < CLICK_PX and abs(moved.y()) < CLICK_PX
            if not is_click and x1 - x0 >= MIN_BOX_PX and y1 - y0 >= MIN_BOX_PX:
                if self.on_box_drawn:
                    self.on_box_drawn(x0, y0, x1, y1)
            elif self.on_box_clicked:
                self.on_box_clicked(start.x(), start.y())
            return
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
        self.canvas.on_box_drawn = self._box_drawn
        self.canvas.on_box_clicked = self._box_clicked
        self.setCentralWidget(self.canvas)
        self.selected: int | None = None
        """Index of the selected box on the current page."""
        self._gray: np.ndarray | None = None
        self.status_label = QLabel()
        self.statusBar().addWidget(self.status_label)
        toolbar = QToolBar("Review", self)
        self.addToolBar(toolbar)
        self.eraser_action = QAction("Eraser (E)", self)
        self.eraser_action.setCheckable(True)
        self.eraser_action.setShortcut(QKeySequence("E"))
        self.eraser_action.toggled.connect(self.set_erase_mode)
        toolbar.addAction(self.eraser_action)
        self.box_action = QAction("Boxes (B)", self)
        self.box_action.setCheckable(True)
        self.box_action.setShortcut(QKeySequence("B"))
        self.box_action.toggled.connect(self.set_box_mode)
        toolbar.addAction(self.box_action)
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
            ("Fill dark (1)", "1", lambda: self.fill(FillMethod.DARK)),
            ("Fill light (2)", "2", lambda: self.fill(FillMethod.LIGHT)),
            ("Fill outlined (3)", "3", lambda: self.fill(FillMethod.OUTLINED)),
            ("Fill local (4)", "4", lambda: self.fill(FillMethod.LOCAL)),
            ("Clear box (X)", "X", self.clear_selected),
            ("Delete box (Del)", QKeySequence.StandardKey.Delete, self.delete_selected),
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
        self._gray = gray
        self.selected = None
        self.canvas.load(gray, mask, [record.boxes[i] for i in review.flagged])
        self.canvas.show_boxes(record.boxes)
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

    def set_box_mode(self, on: bool) -> None:
        """Make left-drag draw boxes (``on``) or paint; kept when changing pages."""
        self.canvas.box_mode = on
        if self.box_action.isChecked() != on:
            self.box_action.setChecked(on)
        self._update_status()

    def select(self, index: int | None) -> None:
        """Select box ``index`` of the current page (``None``: no selection)."""
        self.selected = index
        self.canvas.show_boxes(self.test_set.record(self.page_id).boxes, index)
        self._update_status()

    def fill(self, method: FillMethod) -> None:
        """Add the letters ``method`` finds in the selected box to the paint."""
        box = self._selected_box()
        if box is None or self.canvas.mask is None or self._gray is None:
            return
        new = fill_box(self._gray, self.canvas.mask, box, method)
        added = int(np.count_nonzero((new == TEXT) & (self.canvas.mask != TEXT)))
        if added:
            self.canvas.set_mask(new)
            self.statusBar().showMessage(f"Fill {method.value}: added {added} px", 4000)
        else:
            self.statusBar().showMessage(
                f"Fill {method.value} found nothing new in box {self.selected + 1}: "
                "try another fill (1-4) or the brush", 6000)

    def clear_selected(self) -> None:
        """Erase the paint in and around the selected box (not in other boxes)."""
        box = self._selected_box()
        if box is not None and self.canvas.mask is not None:
            others = [Box(*b) for i, b in enumerate(self.test_set.record(self.page_id).boxes)
                      if i != self.selected]
            self.canvas.set_mask(clear_box(self.canvas.mask, box, others))

    def delete_selected(self) -> None:
        """Delete the selected box (its paint stays) and save the page's boxes."""
        if self.selected is None:
            self.statusBar().showMessage("Select a box first (B, then click it)", 4000)
            return
        remove_box(self.test_set, self.page_id, self.selected)
        self.test_set.save()
        record, review = self.test_set.record(self.page_id), self.test_set.reviews[self.page_id]
        self.canvas.show_flagged([record.boxes[i] for i in review.flagged])
        self.select(None)

    def _selected_box(self) -> Box | None:
        if self.selected is None:
            self.statusBar().showMessage("Select a box first (B, then click it)", 4000)
            return None
        return Box(*self.test_set.record(self.page_id).boxes[self.selected])

    def _box_drawn(self, x0: int, y0: int, x1: int, y1: int) -> None:
        try:
            index = add_box(self.test_set, self.page_id, Box(x0, y0, x1, y1))
        except ValueError as error:
            self.statusBar().showMessage(str(error), 4000)
            return
        self.test_set.save()
        self.select(index)

    def _box_clicked(self, x: float, y: float) -> None:
        self.select(box_at(self.test_set.record(self.page_id).boxes, x, y))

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
            f"{'  BOX MODE' if self.canvas.box_mode else ''}"
            f"  boxes: {len(self.test_set.record(self.page_id).boxes)}"
            f"{'' if self.selected is None else f' (selected {self.selected + 1})'}"
            f"  |  approved {counts['approved']}, checked {counts['checked']},"
            f" draft {counts['draft']}")
        self.setWindowTitle(f"Review ({self.test_set.root.name}) — {self.page_id}")


def run(root: Path) -> int:
    """Open the review window for the test set (or hard-case set) in ``root``."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    window = ReviewWindow(TestSet.load(root))
    window.show()
    return app.exec()
